use std::collections::{BTreeMap, HashMap};

use async_trait::async_trait;
use docx_rs::{
    DocumentChild, Paragraph, ParagraphChild, Run, RunChild, Style, Table, TableCellContent,
    TableChild, TableRowChild,
};
use pdf_oxide::PdfDocument;
use pdf_oxide::layout::TextSpan;

use super::{DocumentParser, RawParsedChunk, SectionBuilder, markdown_table};
use crate::domain::BBox;
use crate::error::AppError;

const PDF_COORD_ORIGIN: &str = "BOTTOMLEFT";
const HEADING_SIZE_RATIO: f32 = 1.15;
const MAX_HEADING_CHARS: usize = 120;
const MAX_HEADING_LEVEL: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Pdf,
    Docx,
    Markdown,
}

impl Format {
    fn detect(filename: &str) -> Result<Self, AppError> {
        let extension = filename
            .rsplit_once('.')
            .map(|(_, extension)| extension.to_lowercase())
            .unwrap_or_default();
        match extension.as_str() {
            "pdf" => Ok(Self::Pdf),
            "docx" => Ok(Self::Docx),
            "md" | "markdown" | "txt" => Ok(Self::Markdown),
            _ => Err(AppError::BadRequest(format!(
                "unsupported file type for {filename:?}: expected .pdf, .docx, .md or .txt"
            ))),
        }
    }
}

/// Pure-Rust parser for digital PDF, DOCX, Markdown and plain text.
#[derive(Debug, Clone, Copy)]
pub struct NativeParser {
    max_chunk_chars: usize,
    chunk_overlap_chars: usize,
}

impl NativeParser {
    pub fn new(max_chunk_chars: usize, chunk_overlap_chars: usize) -> Self {
        Self {
            max_chunk_chars,
            chunk_overlap_chars,
        }
    }

    async fn blocking<F>(
        &self,
        label: &'static str,
        job: F,
    ) -> Result<Vec<RawParsedChunk>, AppError>
    where
        F: FnOnce() -> Result<SectionBuilder, AppError> + Send + 'static,
    {
        let builder =
            tokio::task::spawn_blocking(job)
                .await
                .map_err(|error| match error.is_panic() {
                    true => {
                        tracing::warn!(%error, "{label} parser panicked");
                        AppError::BadRequest(format!("cannot parse {label}: the file is malformed"))
                    }
                    false => {
                        AppError::Internal(format!("{label} parsing task was cancelled: {error}"))
                    }
                })??;
        Ok(builder.finish(self.max_chunk_chars, self.chunk_overlap_chars))
    }
}

#[async_trait]
impl DocumentParser for NativeParser {
    fn kind(&self) -> &'static str {
        "native"
    }

    async fn parse(&self, filename: &str, bytes: &[u8]) -> Result<Vec<RawParsedChunk>, AppError> {
        match Format::detect(filename)? {
            Format::Pdf => {
                let bytes = bytes.to_vec();
                self.blocking("PDF", move || parse_pdf(bytes)).await
            }
            Format::Docx => {
                let bytes = bytes.to_vec();
                self.blocking("DOCX", move || parse_docx(&bytes)).await
            }
            Format::Markdown => {
                let text = std::str::from_utf8(bytes).map_err(|e| {
                    AppError::BadRequest(format!("{filename:?} is not valid UTF-8 text: {e}"))
                })?;
                Ok(parse_markdown(text).finish(self.max_chunk_chars, self.chunk_overlap_chars))
            }
        }
    }
}

fn atx_heading(line: &str) -> Option<(u8, &str)> {
    let indent = line.len() - line.trim_start_matches(' ').len();
    if indent > 3 {
        return None;
    }
    let rest = &line[indent..];
    let hashes = rest.len() - rest.trim_start_matches('#').len();
    if hashes == 0 || hashes > usize::from(MAX_HEADING_LEVEL) {
        return None;
    }
    let title = &rest[hashes..];
    if !title.is_empty() && !title.starts_with([' ', '\t']) {
        return None;
    }
    let title = title.trim().trim_end_matches('#').trim_end();
    Some((hashes as u8, title))
}

fn parse_markdown(text: &str) -> SectionBuilder {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut builder = SectionBuilder::default();
    let mut block: Vec<&str> = Vec::new();
    let mut in_fence = false;
    let flush = |block: &mut Vec<&str>, builder: &mut SectionBuilder| {
        builder.block(&block.join("\n"), None, Vec::new());
        block.clear();
    };
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            block.push(line);
        } else if in_fence {
            block.push(line);
        } else if let Some((level, title)) = atx_heading(line) {
            flush(&mut block, &mut builder);
            builder.heading(level, title);
        } else if line.trim().is_empty() {
            flush(&mut block, &mut builder);
        } else {
            block.push(line);
        }
    }
    flush(&mut block, &mut builder);
    builder
}

fn heading_from_style_id(id: &str) -> Option<u8> {
    let lower = id.to_ascii_lowercase();
    let level: u8 = lower.strip_prefix("heading")?.trim().parse().ok()?;
    (1..=MAX_HEADING_LEVEL).contains(&level).then_some(level)
}

fn heading_from_outline(outline: Option<usize>) -> Option<u8> {
    let level = u8::try_from(outline?).ok()?.checked_add(1)?;
    (level <= MAX_HEADING_LEVEL).then_some(level)
}

fn style_heading_level(style: &Style) -> Option<u8> {
    style
        .name
        .get_heading_number()
        .and_then(|level| u8::try_from(level).ok())
        .filter(|level| (1..=MAX_HEADING_LEVEL).contains(level))
        .or_else(|| heading_from_style_id(&style.style_id))
        .or_else(|| {
            heading_from_outline(style.paragraph_property.outline_lvl.as_ref().map(|o| o.v))
        })
}

fn paragraph_level(paragraph: &Paragraph, styles: &HashMap<String, u8>) -> Option<u8> {
    paragraph
        .property
        .style
        .as_ref()
        .and_then(|style| {
            styles
                .get(&style.val)
                .copied()
                .or_else(|| heading_from_style_id(&style.val))
        })
        .or_else(|| heading_from_outline(paragraph.property.outline_lvl.as_ref().map(|o| o.v)))
}

fn push_run_text(run: &Run, out: &mut String) {
    for child in &run.children {
        match child {
            RunChild::Text(text) => out.push_str(&text.text),
            RunChild::Tab(_) => out.push('\t'),
            RunChild::Break(_) => out.push('\n'),
            _ => {}
        }
    }
}

fn push_paragraph_children(children: &[ParagraphChild], out: &mut String) {
    for child in children {
        match child {
            ParagraphChild::Run(run) => push_run_text(run, out),
            ParagraphChild::Hyperlink(link) => push_paragraph_children(&link.children, out),
            ParagraphChild::Insert(insert) => {
                for inserted in &insert.children {
                    if let docx_rs::InsertChild::Run(run) = inserted {
                        push_run_text(run, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn paragraph_text(paragraph: &Paragraph) -> String {
    let mut out = String::new();
    push_paragraph_children(&paragraph.children, &mut out);
    out
}

fn cell_text(contents: &[TableCellContent]) -> String {
    let mut parts = Vec::new();
    for content in contents {
        match content {
            TableCellContent::Paragraph(paragraph) => parts.push(paragraph_text(paragraph)),
            TableCellContent::Table(table) => parts.extend(table_rows(table).into_iter().flatten()),
            _ => {}
        }
    }
    parts.join(" ")
}

fn table_rows(table: &Table) -> Vec<Vec<String>> {
    table
        .rows
        .iter()
        .map(|TableChild::TableRow(row)| {
            row.cells
                .iter()
                .map(|TableRowChild::TableCell(cell)| cell_text(&cell.children))
                .collect()
        })
        .collect()
}

fn parse_docx(bytes: &[u8]) -> Result<SectionBuilder, AppError> {
    let docx = docx_rs::read_docx(bytes)
        .map_err(|e| AppError::BadRequest(format!("cannot parse DOCX: {e}")))?;
    let styles: HashMap<String, u8> = docx
        .styles
        .styles
        .iter()
        .filter_map(|style| style_heading_level(style).map(|level| (style.style_id.clone(), level)))
        .collect();
    let mut builder = SectionBuilder::default();
    for child in &docx.document.children {
        match child {
            DocumentChild::Paragraph(paragraph) => {
                let text = paragraph_text(paragraph);
                match paragraph_level(paragraph, &styles) {
                    Some(level) => builder.heading(level, &text),
                    None => builder.block(&text, None, Vec::new()),
                }
            }
            DocumentChild::Table(table) => {
                builder.block(&markdown_table(&table_rows(table)), None, Vec::new());
            }
            _ => {}
        }
    }
    Ok(builder)
}

#[derive(Debug, Clone, Copy)]
struct Area {
    l: f32,
    b: f32,
    r: f32,
    t: f32,
}

impl Area {
    fn of(rect: &pdf_oxide::geometry::Rect) -> Self {
        Self {
            l: rect.x,
            b: rect.y,
            r: rect.x + rect.width,
            t: rect.y + rect.height,
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            l: self.l.min(other.l),
            b: self.b.min(other.b),
            r: self.r.max(other.r),
            t: self.t.max(other.t),
        }
    }

    fn contains_center_of(&self, other: &Self) -> bool {
        let x = (other.l + other.r) / 2.0;
        let y = (other.b + other.t) / 2.0;
        (self.l - 1.0..=self.r + 1.0).contains(&x) && (self.b - 1.0..=self.t + 1.0).contains(&y)
    }

    fn to_bbox(self, page_no: u32) -> BBox {
        BBox {
            page_no,
            l: self.l,
            t: self.t,
            r: self.r,
            b: self.b,
            coord_origin: PDF_COORD_ORIGIN.to_owned(),
        }
    }
}

#[derive(Debug)]
struct PdfLine {
    text: String,
    area: Area,
    size: f32,
    tagged_level: Option<u8>,
}

#[derive(Debug)]
enum PdfBlock {
    Line(PdfLine),
    Table { markdown: String, area: Area },
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x2E80..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0xFF00..=0xFFEF | 0x20000..=0x3FFFF)
}

fn join_inline(left: &str, right: &str, needs_gap: bool) -> String {
    let left_end = left.chars().next_back();
    let right_start = right.chars().next();
    let cjk_seam = left_end.is_some_and(is_cjk) || right_start.is_some_and(is_cjk);
    let has_space =
        left_end.is_some_and(char::is_whitespace) || right_start.is_some_and(char::is_whitespace);
    if needs_gap && !cjk_seam && !has_space {
        format!("{left} {right}")
    } else {
        format!("{left}{right}")
    }
}

fn group_lines(spans: Vec<TextSpan>, tables: &[Area]) -> Vec<PdfLine> {
    let mut lines: Vec<PdfLine> = Vec::new();
    for span in spans {
        if span.artifact_type.is_some() || span.text.trim().is_empty() {
            continue;
        }
        let area = Area::of(&span.bbox);
        if tables.iter().any(|table| table.contains_center_of(&area)) {
            continue;
        }
        let size = span.font_size.max(1.0);
        if let Some(line) = lines.last_mut() {
            let line_center = (line.area.b + line.area.t) / 2.0;
            let span_center = (area.b + area.t) / 2.0;
            let tolerance = 0.5 * line.size.max(size);
            if (line_center - span_center).abs() <= tolerance && area.l >= line.area.l {
                let gap = area.l - line.area.r;
                line.text = join_inline(&line.text, &span.text, gap > 0.2 * size);
                line.area = line.area.union(area);
                line.size = line.size.max(size);
                line.tagged_level = line.tagged_level.or(span.heading_level);
                continue;
            }
        }
        lines.push(PdfLine {
            text: span.text,
            area,
            size,
            tagged_level: span.heading_level,
        });
    }
    for line in &mut lines {
        line.text = line.text.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    lines
}

fn page_blocks(
    spans: Vec<TextSpan>,
    tables: Vec<pdf_oxide::structure::table_extractor::Table>,
) -> Vec<PdfBlock> {
    let tables: Vec<(String, Area)> = tables
        .into_iter()
        .filter_map(|table| {
            let area = table.bbox.as_ref().map(Area::of).or_else(|| {
                table
                    .rows
                    .iter()
                    .flat_map(|row| row.cells.iter())
                    .filter_map(|cell| cell.bbox.as_ref().map(Area::of))
                    .reduce(Area::union)
            })?;
            let rows: Vec<Vec<String>> = table
                .rows
                .iter()
                .map(|row| row.cells.iter().map(|cell| cell.text.clone()).collect())
                .collect();
            let markdown = markdown_table(&rows);
            (!markdown.is_empty()).then_some((markdown, area))
        })
        .collect();
    let areas: Vec<Area> = tables.iter().map(|(_, area)| *area).collect();
    let mut blocks: Vec<PdfBlock> = group_lines(spans, &areas)
        .into_iter()
        .map(PdfBlock::Line)
        .collect();
    for (markdown, area) in tables {
        let position = blocks
            .iter()
            .position(|block| matches!(block, PdfBlock::Line(line) if line.area.t < area.t))
            .unwrap_or(blocks.len());
        blocks.insert(position, PdfBlock::Table { markdown, area });
    }
    blocks
}

fn size_key(size: f32) -> u32 {
    (size * 2.0).round().max(0.0) as u32
}

struct HeadingScale {
    body_size: f32,
    levels: BTreeMap<u32, u8>,
}

impl HeadingScale {
    fn from_pages(pages: &[(u32, Vec<PdfBlock>)]) -> Self {
        let lines = || {
            pages
                .iter()
                .flat_map(|(_, blocks)| blocks.iter())
                .filter_map(|block| match block {
                    PdfBlock::Line(line) => Some(line),
                    PdfBlock::Table { .. } => None,
                })
        };
        let mut weight: BTreeMap<u32, usize> = BTreeMap::new();
        for line in lines() {
            *weight.entry(size_key(line.size)).or_insert(0) += line.text.chars().count();
        }
        let body_key = weight
            .iter()
            .max_by_key(|(key, count)| (**count, std::cmp::Reverse(**key)))
            .map(|(key, _)| *key)
            .unwrap_or(0);
        let body_size = body_key as f32 / 2.0;
        let mut scale = Self {
            body_size,
            levels: BTreeMap::new(),
        };
        let mut heading_keys: Vec<u32> = lines()
            .filter(|line| scale.is_heading_size(line))
            .map(|line| size_key(line.size))
            .collect();
        heading_keys.sort_unstable_by(|a, b| b.cmp(a));
        heading_keys.dedup();
        for (rank, key) in heading_keys.into_iter().enumerate() {
            let level = u8::try_from(rank + 1)
                .unwrap_or(MAX_HEADING_LEVEL)
                .min(MAX_HEADING_LEVEL);
            scale.levels.insert(key, level);
        }
        scale
    }

    fn is_heading_size(&self, line: &PdfLine) -> bool {
        self.body_size > 0.0
            && line.size >= self.body_size * HEADING_SIZE_RATIO
            && line.text.chars().count() <= MAX_HEADING_CHARS
    }

    fn level(&self, line: &PdfLine) -> Option<u8> {
        if let Some(level) = line
            .tagged_level
            .filter(|level| (1..=MAX_HEADING_LEVEL).contains(level))
        {
            return Some(level);
        }
        if !self.is_heading_size(line) {
            return None;
        }
        self.levels.get(&size_key(line.size)).copied()
    }
}

struct OpenParagraph {
    text: String,
    area: Area,
    last: Area,
    size: f32,
}

fn pdf_error(error: pdf_oxide::Error) -> AppError {
    AppError::BadRequest(format!("cannot parse PDF: {error}"))
}

pub(crate) enum PdfClassification {
    PureDigital(Vec<RawParsedChunk>),
    ImageOnlyScanned { page_count: usize },
    MixedOrUnparsed { page_count: Option<usize> },
}

/// Classifies a PDF in pure Rust before deciding whether `docling_serve` OCR is
/// needed: zero-image PDFs with extractable text are parsed locally (~1000x
/// faster with exact Unicode), image-only PDFs are flagged for `force_ocr=true`,
/// and mixed or malformed PDFs fall through to `docling_serve` unchanged.
pub(crate) fn classify_pdf_for_docling(
    bytes: Vec<u8>,
    max_chunk_chars: usize,
    chunk_overlap_chars: usize,
) -> PdfClassification {
    let Ok(document) = PdfDocument::from_bytes(bytes) else {
        return PdfClassification::MixedOrUnparsed { page_count: None };
    };
    let Ok(page_count) = document.page_count() else {
        return PdfClassification::MixedOrUnparsed { page_count: None };
    };
    if page_count == 0 {
        return PdfClassification::MixedOrUnparsed { page_count: None };
    }
    let known = Some(page_count);
    let mut page_spans = Vec::with_capacity(page_count);
    let mut any_image = false;
    let mut any_text = false;
    for index in 0..page_count {
        let Ok(page_no) = u32::try_from(index + 1) else {
            return PdfClassification::MixedOrUnparsed { page_count: known };
        };
        let Ok(images) = document.extract_images(index) else {
            return PdfClassification::MixedOrUnparsed { page_count: known };
        };
        if !images.is_empty() {
            any_image = true;
        }
        let Ok(spans) = document.extract_spans(index) else {
            return PdfClassification::MixedOrUnparsed { page_count: known };
        };
        let has_page_text = spans
            .iter()
            .any(|span| span.artifact_type.is_none() && !span.text.trim().is_empty());
        if has_page_text {
            any_text = true;
            if any_image {
                // Early exit: mixed PDF (has both text and images) goes straight to docling_serve.
                return PdfClassification::MixedOrUnparsed { page_count: known };
            }
        }
        if !any_image {
            page_spans.push((index, page_no, spans));
        }
    }
    if !any_text {
        return PdfClassification::ImageOnlyScanned { page_count };
    }
    if any_image {
        return PdfClassification::MixedOrUnparsed { page_count: known };
    }
    let mut pages = Vec::with_capacity(page_spans.len());
    for (index, page_no, spans) in page_spans {
        let Ok(tables) = document.extract_tables(index) else {
            return PdfClassification::MixedOrUnparsed { page_count: known };
        };
        pages.push((page_no, page_blocks(spans, tables)));
    }
    if pages.iter().all(|(_, blocks)| blocks.is_empty()) {
        return PdfClassification::MixedOrUnparsed { page_count: known };
    }
    let builder = build_pdf_sections(pages);
    PdfClassification::PureDigital(builder.finish(max_chunk_chars, chunk_overlap_chars))
}

fn build_pdf_sections(pages: Vec<(u32, Vec<PdfBlock>)>) -> SectionBuilder {
    let scale = HeadingScale::from_pages(&pages);
    let mut builder = SectionBuilder::default();
    for (page_no, blocks) in pages {
        let mut paragraph: Option<OpenParagraph> = None;
        let emit = |paragraph: &mut Option<OpenParagraph>, builder: &mut SectionBuilder| {
            if let Some(done) = paragraph.take() {
                builder.block(&done.text, Some(page_no), vec![done.area.to_bbox(page_no)]);
            }
        };
        for block in blocks {
            match block {
                PdfBlock::Table { markdown, area } => {
                    emit(&mut paragraph, &mut builder);
                    builder.block(&markdown, Some(page_no), vec![area.to_bbox(page_no)]);
                }
                PdfBlock::Line(line) => {
                    if let Some(level) = scale.level(&line) {
                        emit(&mut paragraph, &mut builder);
                        builder.heading(level, &line.text);
                        continue;
                    }
                    match paragraph.as_mut() {
                        Some(open)
                            if open.last.b - line.area.t <= 0.8 * open.size.max(line.size) =>
                        {
                            open.text = join_inline(&open.text, &line.text, true);
                            open.area = open.area.union(line.area);
                            open.last = line.area;
                            open.size = open.size.max(line.size);
                        }
                        _ => {
                            emit(&mut paragraph, &mut builder);
                            paragraph = Some(OpenParagraph {
                                text: line.text,
                                area: line.area,
                                last: line.area,
                                size: line.size,
                            });
                        }
                    }
                }
            }
        }
        emit(&mut paragraph, &mut builder);
    }
    builder
}

fn parse_pdf(bytes: Vec<u8>) -> Result<SectionBuilder, AppError> {
    let document = PdfDocument::from_bytes(bytes).map_err(pdf_error)?;
    let page_count = document.page_count().map_err(pdf_error)?;
    let mut pages = Vec::with_capacity(page_count);
    for index in 0..page_count {
        let page_no = u32::try_from(index + 1)
            .map_err(|_| AppError::BadRequest("PDF has too many pages".to_owned()))?;
        let spans = document.extract_spans(index).map_err(pdf_error)?;
        let tables = document.extract_tables(index).map_err(pdf_error)?;
        pages.push((page_no, page_blocks(spans, tables)));
    }
    if pages.iter().all(|(_, blocks)| blocks.is_empty()) {
        return Err(AppError::BadRequest(
            "PDF has no extractable text layer (scanned image?); use PARSER_PROVIDER=docling_serve with OCR".to_owned(),
        ));
    }
    Ok(build_pdf_sections(pages))
}
