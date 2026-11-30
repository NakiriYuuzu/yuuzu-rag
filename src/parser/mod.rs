pub mod docling;
pub mod native;

use async_trait::async_trait;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::domain::{AclGroups, BBox, ChunkMetadata, ChunkRecord};
use crate::error::AppError;
use crate::resilience::BreakerState;

const BLOCK_SEP: &str = "\n\n";

pub const NAMESPACE_YUUZU_DOC: Uuid = Uuid::from_u128(0x6f1c_2d0e_8a4b_5e37_9c21_4b7d_e0a3_9f51);
pub const NAMESPACE_YUUZU_CHUNK: Uuid = Uuid::from_u128(0x2b8e_9a64_3f17_5c0d_a4e2_71c9_5d38_b6f0);

#[async_trait]
pub trait DocumentParser: Send + Sync {
    fn kind(&self) -> &'static str;

    fn circuit_state(&self) -> Option<BreakerState> {
        None
    }

    async fn parse(&self, filename: &str, bytes: &[u8]) -> Result<Vec<RawParsedChunk>, AppError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawParsedChunk {
    pub text: String,
    pub page_no: Option<u32>,
    pub headings: Vec<String>,
    pub bboxes: Vec<BBox>,
}

/// How the document id is derived: `Replace` makes re-uploads of identical bytes
/// collide on purpose, `Versioned` salts the id so several copies coexist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocIdMode {
    Replace,
    Versioned { upload_id: Uuid },
}

#[derive(Debug, Clone, Copy)]
pub struct EnrichRequest<'a> {
    pub kb_id: &'a str,
    pub filename: &'a str,
    pub file_bytes: &'a [u8],
    pub acl_groups: &'a AclGroups,
    pub template_type: &'a str,
    pub effective_date: Option<&'a str>,
    pub mode: DocIdMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnrichedDocument {
    pub doc_id: String,
    pub source_hash: String,
    pub chunks: Vec<ChunkRecord>,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn doc_id_for(kb_id: &str, filename: &str, source_hash: &str, mode: DocIdMode) -> Uuid {
    // Length-prefix variable fields so `kb_id` and `filename` containing `:`
    // can never collide across knowledge bases.
    let name = match mode {
        DocIdMode::Replace => format!(
            "replace:{}:{kb_id}:{}:{filename}:{source_hash}",
            kb_id.len(),
            filename.len()
        ),
        DocIdMode::Versioned { upload_id } => format!(
            "versioned:{}:{kb_id}:{}:{filename}:{source_hash}:{upload_id}",
            kb_id.len(),
            filename.len()
        ),
    };
    Uuid::new_v5(&NAMESPACE_YUUZU_DOC, name.as_bytes())
}

pub fn chunk_id_for(kb_id: &str, doc_id: &str, chunk_index: u32) -> Uuid {
    Uuid::new_v5(
        &NAMESPACE_YUUZU_CHUNK,
        format!("{kb_id}:{doc_id}:{chunk_index}").as_bytes(),
    )
}

pub fn enrich_chunks(
    raw: Vec<RawParsedChunk>,
    request: &EnrichRequest<'_>,
) -> Result<EnrichedDocument, AppError> {
    let source_hash = sha256_hex(request.file_bytes);
    let doc_id =
        doc_id_for(request.kb_id, request.filename, &source_hash, request.mode).to_string();
    let mut chunks = Vec::new();
    for chunk in raw {
        let body = chunk.text.trim();
        if body.is_empty() {
            continue;
        }
        let chunk_index = u32::try_from(chunks.len()).map_err(|_| {
            AppError::BadRequest("document produced more chunks than supported".to_owned())
        })?;
        let headings: Vec<String> = chunk
            .headings
            .iter()
            .map(|heading| heading.trim())
            .filter(|heading| !heading.is_empty())
            .map(str::to_owned)
            .collect();
        let content = with_heading_prefix(body, &headings);
        let page_no = chunk
            .bboxes
            .iter()
            .map(|bbox| bbox.page_no)
            .min()
            .or(chunk.page_no);
        chunks.push(ChunkRecord {
            content,
            metadata: ChunkMetadata {
                chunk_id: chunk_id_for(request.kb_id, &doc_id, chunk_index),
                kb_id: request.kb_id.to_owned(),
                doc_id: doc_id.clone(),
                filename: request.filename.to_owned(),
                source_hash: source_hash.clone(),
                acl_groups: request.acl_groups.as_slice().to_vec(),
                template_type: request.template_type.to_owned(),
                effective_date: request.effective_date.map(str::to_owned),
                chunk_index,
                page_no,
                headings,
                bboxes: chunk.bboxes,
                enabled: true,
            },
        });
    }
    Ok(EnrichedDocument {
        doc_id,
        source_hash,
        chunks,
    })
}

fn with_heading_prefix(body: &str, headings: &[String]) -> String {
    if headings.is_empty() {
        return body.to_owned();
    }
    let prefix = format!("[章節: {}]\n", headings.join(" > "));
    if body.starts_with(&prefix) {
        body.to_owned()
    } else {
        format!("{prefix}{body}")
    }
}

/// Splits chunks longer than `max_chunk_chars` (in characters) on paragraph,
/// line and sentence boundaries, carrying up to `overlap_chars` of trailing
/// context into the next piece. A Markdown table row is never cut, even when
/// a single row alone exceeds the limit.
pub fn split_oversized(
    chunks: Vec<RawParsedChunk>,
    max_chunk_chars: usize,
    overlap_chars: usize,
) -> Vec<RawParsedChunk> {
    let max = max_chunk_chars.max(1);
    let overlap = overlap_chars.min(max - 1);
    let mut out = Vec::new();
    for chunk in chunks {
        if char_len(&chunk.text) <= max {
            out.push(chunk);
            continue;
        }
        for text in pack_units(segment_units(&chunk.text, max), max, overlap) {
            out.push(RawParsedChunk {
                text,
                page_no: chunk.page_no,
                headings: chunk.headings.clone(),
                bboxes: chunk.bboxes.clone(),
            });
        }
    }
    out
}

#[derive(Debug)]
struct Unit {
    text: String,
    chars: usize,
    atomic: bool,
}

impl Unit {
    fn new(text: String, atomic: bool) -> Self {
        let chars = char_len(&text);
        Self {
            text,
            chars,
            atomic,
        }
    }
}

fn char_len(text: &str) -> usize {
    text.chars().count()
}

fn is_table_line(line: &str) -> bool {
    line.trim_start().starts_with('|')
}

fn segment_units(text: &str, max: usize) -> Vec<Unit> {
    let mut units = Vec::new();
    let sentence_budget = max.saturating_sub(BLOCK_SEP.len()).max(1);
    let blocks: Vec<&str> = text
        .split(BLOCK_SEP)
        .filter(|block| !block.trim().is_empty())
        .collect();
    let last_block = blocks.len().saturating_sub(1);
    for (block_index, block) in blocks.iter().enumerate() {
        let block_sep = if block_index == last_block {
            ""
        } else {
            BLOCK_SEP
        };
        if char_len(block) + block_sep.len() <= max && !block.lines().any(is_table_line) {
            units.push(Unit::new(format!("{block}{block_sep}"), false));
            continue;
        }
        let lines: Vec<&str> = block.lines().collect();
        let last_line = lines.len().saturating_sub(1);
        for (line_index, line) in lines.iter().enumerate() {
            let sep = if line_index == last_line {
                block_sep
            } else {
                "\n"
            };
            if is_table_line(line) {
                units.push(Unit::new(format!("{line}{sep}"), true));
            } else if char_len(line) + sep.len() <= max {
                units.push(Unit::new(format!("{line}{sep}"), false));
            } else {
                let sentences = split_sentences(line);
                let last_sentence = sentences.len().saturating_sub(1);
                for (index, sentence) in sentences.into_iter().enumerate() {
                    let tail = if index == last_sentence { sep } else { "" };
                    for piece in hard_split(&sentence, sentence_budget) {
                        units.push(Unit::new(piece, false));
                    }
                    if !tail.is_empty()
                        && let Some(last) = units.last_mut()
                    {
                        last.text.push_str(tail);
                        last.chars += char_len(tail);
                    }
                }
            }
        }
    }
    units
}

fn split_sentences(line: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        current.push(c);
        let cjk_end = matches!(c, '。' | '！' | '？' | '；');
        let latin_end = matches!(c, '.' | '!' | '?' | ';')
            && chars.peek().is_none_or(|next| next.is_whitespace());
        if cjk_end || latin_end {
            while let Some(space) = chars.next_if(|next| next.is_whitespace()) {
                current.push(space);
            }
            sentences.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        sentences.push(current);
    }
    sentences
}

fn hard_split(text: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut count = 0;
    for (idx, _) in text.char_indices() {
        if count == max {
            out.push(text[start..idx].to_owned());
            start = idx;
            count = 0;
        }
        count += 1;
    }
    if start < text.len() {
        out.push(text[start..].to_owned());
    }
    out
}

fn tail_chars(text: &str, count: usize) -> String {
    let Some((byte_idx, _)) = text.char_indices().rev().nth(count.saturating_sub(1)) else {
        return if count == 0 {
            String::new()
        } else {
            text.to_owned()
        };
    };
    text[byte_idx..].to_owned()
}

fn pack_units(units: Vec<Unit>, max: usize, overlap: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut current: Vec<&Unit> = Vec::new();
    let mut current_len = 0;
    let mut carried = String::new();
    for unit in &units {
        let unit_len = unit.chars;
        if !current.is_empty() && current_len + unit_len > max {
            let mut piece = String::with_capacity(
                carried.len() + current.iter().map(|u| u.text.len()).sum::<usize>(),
            );
            piece.push_str(&carried);
            for u in &current {
                piece.push_str(&u.text);
            }
            let (mut next_carried, mut next_len) = overlap_tail(&current, overlap);
            if next_len + unit_len > max {
                next_carried.clear();
                next_len = 0;
            }
            carried = next_carried;
            pieces.push(piece);
            current.clear();
            current_len = next_len;
        }
        current.push(unit);
        current_len += unit_len;
    }
    if !current.is_empty() {
        let mut piece = String::with_capacity(
            carried.len() + current.iter().map(|u| u.text.len()).sum::<usize>(),
        );
        piece.push_str(&carried);
        for u in &current {
            piece.push_str(&u.text);
        }
        pieces.push(piece);
    }
    pieces
        .into_iter()
        .map(|piece| piece.trim().to_owned())
        .filter(|piece| !piece.is_empty())
        .collect()
}

fn concat_units(units: &[&Unit]) -> String {
    let mut out = String::with_capacity(units.iter().map(|u| u.text.len()).sum());
    for unit in units {
        out.push_str(&unit.text);
    }
    out
}

fn overlap_tail(units: &[&Unit], overlap: usize) -> (String, usize) {
    if overlap == 0 {
        return (String::new(), 0);
    }
    let mut taken = 0;
    let mut start = units.len();
    while start > 0 {
        let len = units[start - 1].chars;
        if taken + len > overlap {
            break;
        }
        taken += len;
        start -= 1;
    }
    if start < units.len() {
        return (concat_units(&units[start..]), taken);
    }
    match units.last() {
        Some(last) if !last.atomic => {
            let tail = tail_chars(&last.text, overlap);
            let len = overlap.min(last.chars);
            (tail, len)
        }
        _ => (String::new(), 0),
    }
}

pub(crate) fn markdown_table(rows: &[Vec<String>]) -> String {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    if columns == 0 {
        return String::new();
    }
    let render = |row: &[String]| {
        let cells: Vec<String> = (0..columns)
            .map(|index| {
                row.get(index)
                    .map(|cell| escape_cell(cell))
                    .unwrap_or_default()
            })
            .collect();
        format!("| {} |", cells.join(" | "))
    };
    let mut lines = vec![render(&rows[0])];
    lines.push(format!("|{}", " --- |".repeat(columns)));
    lines.extend(rows[1..].iter().map(|row| render(row)));
    lines.join("\n")
}

fn escape_cell(cell: &str) -> String {
    cell.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

#[derive(Debug, Default)]
pub(crate) struct SectionBuilder {
    headings: Vec<(u8, String)>,
    page_no: Option<u32>,
    blocks: Vec<String>,
    bboxes: Vec<BBox>,
    chunks: Vec<RawParsedChunk>,
}

impl SectionBuilder {
    pub(crate) fn heading(&mut self, level: u8, text: &str) {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            return;
        }
        self.flush();
        while self
            .headings
            .last()
            .is_some_and(|(existing, _)| *existing >= level)
        {
            self.headings.pop();
        }
        self.headings.push((level, text));
    }

    pub(crate) fn block(&mut self, text: &str, page_no: Option<u32>, bboxes: Vec<BBox>) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        if !self.blocks.is_empty() && self.page_no != page_no {
            self.flush();
        }
        self.page_no = page_no;
        self.blocks.push(text.to_owned());
        self.bboxes.extend(bboxes);
    }

    fn flush(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        self.chunks.push(RawParsedChunk {
            text: self.blocks.join("\n\n"),
            page_no: self.page_no,
            headings: self.headings.iter().map(|(_, text)| text.clone()).collect(),
            bboxes: std::mem::take(&mut self.bboxes),
        });
        self.blocks.clear();
    }

    pub(crate) fn finish(
        mut self,
        max_chunk_chars: usize,
        overlap_chars: usize,
    ) -> Vec<RawParsedChunk> {
        self.flush();
        split_oversized(self.chunks, max_chunk_chars, overlap_chars)
    }
}
