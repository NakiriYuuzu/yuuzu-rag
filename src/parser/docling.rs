use std::collections::{HashSet, VecDeque};
use std::sync::LazyLock;

use async_trait::async_trait;
use regex::Regex;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use reqwest::multipart::{Form, Part};
use secrecy::ExposeSecret;
use serde::Deserialize;
use url::Url;

use super::native::{PdfClassification, classify_pdf_for_docling};
use super::{DocumentParser, RawParsedChunk, SectionBuilder, markdown_table};
use crate::config::{
    DoclingOcrEngine, DoclingServeConfig, DoclingTableMode, DoclingVlmApiConfig, ResilienceConfig,
    ensure_allowed_origin,
};
use crate::domain::BBox;
use crate::error::AppError;
use crate::providers::{HttpTransport, endpoint};
use crate::resilience::BreakerState;

const PROVIDER: &str = "docling_serve";
const CONVERT_PATH: &str = "/v1/convert/file";
const TITLE_LEVEL: u8 = 0;
const DEFAULT_VLM_OCR_PROMPT: &str = "你是 OCR 引擎。逐字轉錄這張圖片中的所有文字，輸出 Markdown。保留原文字形（繁體中文不可轉簡體），不要改寫、摘要或翻譯。直排文字依「由右至左、由上而下」的閱讀順序輸出。表格請用 Markdown 表格。無法辨認的字以 □ 代替，不要猜測。只輸出轉錄內容。";
const VLM_API_CONCURRENCY: u32 = 4;

/// Parser backed by an external docling-serve (or unified OCR gateway) instance;
/// reads the full `DoclingDocument` JSON so every chunk keeps its `prov` page and bbox.
pub struct DoclingServeParser {
    transport: HttpTransport,
    url: Url,
    headers: HeaderMap,
    do_ocr: bool,
    ocr_engine: DoclingOcrEngine,
    ocr_lang: Vec<String>,
    do_table_structure: bool,
    table_mode: DoclingTableMode,
    images_scale: Option<f32>,
    hybrid_min_conf: Option<f32>,
    page_batch_size: usize,
    vlm_api: Option<DoclingVlmApiConfig>,
    timeout_secs: u64,
    max_chunk_chars: usize,
    chunk_overlap_chars: usize,
}

impl DoclingServeParser {
    pub fn new(
        config: &DoclingServeConfig,
        resilience: &ResilienceConfig,
    ) -> Result<Self, AppError> {
        let mut headers = HeaderMap::new();
        if let Some(key) = &config.api_key {
            let mut value = HeaderValue::from_str(key.expose_secret()).map_err(|_| {
                AppError::Config(
                    "DOCLING_SERVE_API_KEY contains characters not allowed in an HTTP header"
                        .to_owned(),
                )
            })?;
            value.set_sensitive(true);
            headers.insert(HeaderName::from_static("x-api-key"), value);
        }
        if config.do_ocr && config.ocr_engine.uses_vlm_api() {
            let vlm = config.vlm_api.as_ref().ok_or_else(|| {
                AppError::Config(
                    "DOCLING_VLM_API_URL and DOCLING_VLM_API_MODEL are required when DOCLING_OCR_ENGINE=vlm_api or hybrid"
                        .to_owned(),
                )
            })?;
            if !vlm.custom_provider {
                ensure_allowed_origin("DOCLING_VLM_API_MODEL", vlm.model.as_str())?;
            }
        }
        Ok(Self {
            transport: HttpTransport::new(
                PROVIDER,
                config.connect_timeout,
                config.timeout,
                resilience,
            )?,
            url: endpoint(&config.base_url, CONVERT_PATH),
            headers,
            do_ocr: config.do_ocr,
            ocr_engine: config.ocr_engine,
            ocr_lang: config.ocr_lang.clone(),
            do_table_structure: config.do_table_structure,
            table_mode: config.table_mode,
            images_scale: config.images_scale,
            hybrid_min_conf: config.hybrid_min_conf,
            page_batch_size: config.page_batch_size,
            vlm_api: config.vlm_api.clone(),
            timeout_secs: config.timeout.as_secs(),
            max_chunk_chars: config.max_chunk_chars,
            chunk_overlap_chars: config.chunk_overlap_chars,
        })
    }

    fn vlm_api_json(&self) -> Result<String, AppError> {
        let vlm = self.vlm_api.as_ref().ok_or_else(|| {
            AppError::Config(
                "DOCLING_VLM_API_URL and DOCLING_VLM_API_MODEL are required when DOCLING_OCR_ENGINE=vlm_api or hybrid"
                    .to_owned(),
            )
        })?;
        let chat_url = normalize_chat_completions_url(&vlm.url);
        let mut api_headers = serde_json::Map::new();
        if let Some(key) = &vlm.api_key {
            let secret = key.expose_secret().trim();
            if !secret.is_empty() {
                api_headers.insert(
                    "Authorization".to_owned(),
                    serde_json::Value::String(format!("Bearer {secret}")),
                );
            }
        }
        for (name, value) in &vlm.extra_headers {
            let text = value.to_str().map_err(|_| {
                AppError::Config(format!(
                    "DOCLING_VLM_EXTRA_HEADERS header {name:?} contains non-UTF-8 bytes"
                ))
            })?;
            if name.as_str().eq_ignore_ascii_case("authorization") {
                api_headers.remove("Authorization");
            }
            api_headers.insert(
                name.as_str().to_owned(),
                serde_json::Value::String(text.to_owned()),
            );
        }
        let prompt = vlm
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .unwrap_or(DEFAULT_VLM_OCR_PROMPT);
        let payload = serde_json::json!({
            "url": chat_url.as_str(),
            "headers": api_headers,
            "params": {
                "model": vlm.model.as_str(),
                "max_completion_tokens": 4096
            },
            "timeout": self.timeout_secs.max(30),
            "concurrency": VLM_API_CONCURRENCY,
            "prompt": prompt,
            "scale": self.images_scale.unwrap_or(2.0),
            "response_format": "markdown",
            "temperature": 0.0
        });
        serde_json::to_string(&payload).map_err(|e| {
            AppError::Internal(format!("cannot serialize vlm_pipeline_model_api: {e}"))
        })
    }

    fn form(
        &self,
        filename: &str,
        bytes: &[u8],
        force_ocr: bool,
        page_range: Option<(u32, u32)>,
    ) -> Result<Form, AppError> {
        let file = Part::bytes(bytes.to_vec())
            .file_name(filename.to_owned())
            .mime_str(mime_for(filename))
            .map_err(|e| AppError::Internal(format!("cannot build docling upload part: {e}")))?;
        let mut form = Form::new()
            .part("files", file)
            .text("to_formats", "json")
            .text("image_export_mode", "placeholder");
        if let Some(scale) = self.images_scale {
            form = form.text("images_scale", scale.to_string());
        }
        if let Some((start, end)) = page_range {
            form = form
                .text("page_range", start.to_string())
                .text("page_range", end.to_string());
        }

        if self.do_ocr && self.ocr_engine.is_vlm_pipeline() {
            form = form.text("pipeline", "vlm");
            match self.ocr_engine {
                DoclingOcrEngine::GraniteDocling => {
                    form = form.text("vlm_pipeline_model", "granite_docling");
                }
                DoclingOcrEngine::GraniteVision => {
                    form = form.text("vlm_pipeline_model", "granite_vision");
                }
                DoclingOcrEngine::SmolDocling => {
                    form = form.text("vlm_pipeline_model", "smoldocling");
                }
                _ => {}
            }
            return Ok(form);
        }

        form = form
            .text("pipeline", "standard")
            .text("do_ocr", self.do_ocr.to_string())
            .text("ocr_engine", self.ocr_engine.as_str())
            .text("ocr_preset", self.ocr_engine.as_str())
            .text("do_table_structure", self.do_table_structure.to_string())
            .text("table_mode", self.table_mode.as_str());
        if force_ocr && self.do_ocr {
            form = form.text("force_ocr", "true");
        }
        for lang in &self.ocr_lang {
            form = form.text("ocr_lang", lang.clone());
        }
        if self.do_ocr
            && self.ocr_engine == DoclingOcrEngine::Hybrid
            && let Some(min_conf) = self.hybrid_min_conf
        {
            form = form.text("hybrid_min_conf", min_conf.to_string());
        }
        if self.do_ocr && self.ocr_engine.uses_vlm_api() {
            let custom = self.vlm_api.as_ref().is_some_and(|vlm| vlm.custom_provider);
            form = form
                .text("vlm_pipeline_model_api", self.vlm_api_json()?)
                .text("vlm_custom_provider", if custom { "true" } else { "false" });
        }
        Ok(form)
    }
}

fn normalize_chat_completions_url(base: &Url) -> Url {
    let trimmed = base.path().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        return base.clone();
    }
    endpoint(base, "/chat/completions")
}

#[async_trait]
impl DocumentParser for DoclingServeParser {
    fn kind(&self) -> &'static str {
        PROVIDER
    }

    fn circuit_state(&self) -> Option<BreakerState> {
        Some(self.transport.breaker_state())
    }

    async fn parse(&self, filename: &str, bytes: &[u8]) -> Result<Vec<RawParsedChunk>, AppError> {
        let mut force_ocr = false;
        let mut page_count: Option<usize> = None;
        let is_pdf = filename
            .rsplit_once('.')
            .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("pdf"));
        if is_pdf {
            let owned = bytes.to_vec();
            let max_chars = self.max_chunk_chars;
            let overlap = self.chunk_overlap_chars;
            if let Ok(classification) = tokio::task::spawn_blocking(move || {
                classify_pdf_for_docling(owned, max_chars, overlap)
            })
            .await
            {
                match classification {
                    PdfClassification::PureDigital(chunks) => return Ok(chunks),
                    PdfClassification::ImageOnlyScanned { page_count: pages } => {
                        force_ocr = true;
                        page_count = Some(pages);
                    }
                    PdfClassification::MixedOrUnparsed { page_count: pages } => {
                        page_count = pages;
                    }
                }
            }
        }
        let batch_size = self.page_batch_size;
        if is_pdf
            && batch_size > 0
            && let Some(total_pages) = page_count
            && total_pages > batch_size
        {
            let mut builder = SectionBuilder::default();
            let mut seen_furniture = HashSet::new();
            let mut start: usize = 1;
            while start <= total_pages {
                let end = (start + batch_size - 1).min(total_pages);
                let range = (
                    u32::try_from(start).unwrap_or(u32::MAX),
                    u32::try_from(end).unwrap_or(u32::MAX),
                );
                let response: ConvertResponse = self
                    .transport
                    .post_multipart(&self.url, &self.headers, || {
                        self.form(filename, bytes, force_ocr, Some(range))
                    })
                    .await?;
                let document = response.into_document()?;
                document.append_into(&mut builder, &mut seen_furniture);
                start = end + 1;
            }
            return Ok(builder.finish(self.max_chunk_chars, self.chunk_overlap_chars));
        }

        let response: ConvertResponse = self
            .transport
            .post_multipart(&self.url, &self.headers, || {
                self.form(filename, bytes, force_ocr, None)
            })
            .await?;
        let document = response.into_document()?;
        let mut builder = SectionBuilder::default();
        let mut seen_furniture = HashSet::new();
        document.append_into(&mut builder, &mut seen_furniture);
        Ok(builder.finish(self.max_chunk_chars, self.chunk_overlap_chars))
    }
}

fn mime_for(filename: &str) -> &'static str {
    let extension = filename
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "md" | "markdown" => "text/markdown",
        "txt" => "text/plain",
        "html" | "htm" => "text/html",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "tif" | "tiff" => "image/tiff",
        _ => "application/octet-stream",
    }
}

#[derive(Debug, Deserialize)]
struct ConvertResponse {
    document: ConvertedDocument,
    #[serde(default)]
    status: String,
    #[serde(default)]
    errors: Vec<serde_json::Value>,
}

impl ConvertResponse {
    fn into_document(self) -> Result<DoclingDocument, AppError> {
        if !matches!(self.status.as_str(), "success" | "partial_success") {
            let details: Vec<String> = self
                .errors
                .iter()
                .map(|error| {
                    error
                        .get("error_message")
                        .and_then(serde_json::Value::as_str)
                        .map_or_else(|| error.to_string(), str::to_owned)
                })
                .collect();
            return Err(AppError::invalid_response(
                PROVIDER,
                format!(
                    "conversion status {:?}: {}",
                    self.status,
                    details.join("; ")
                ),
            ));
        }
        self.document.json_content.ok_or_else(|| {
            AppError::invalid_response(PROVIDER, "response has no json_content DoclingDocument")
        })
    }
}

#[derive(Debug, Deserialize)]
struct ConvertedDocument {
    #[serde(default)]
    json_content: Option<DoclingDocument>,
}

#[derive(Debug, Deserialize)]
struct RefItem {
    #[serde(rename = "$ref")]
    reference: String,
}

#[derive(Debug, Default, Deserialize)]
struct Node {
    #[serde(default)]
    children: Vec<RefItem>,
}

#[derive(Debug, Deserialize)]
struct DoclingBox {
    l: f32,
    t: f32,
    r: f32,
    b: f32,
    #[serde(default = "default_coord_origin")]
    coord_origin: String,
}

fn default_coord_origin() -> String {
    "TOPLEFT".to_owned()
}

#[derive(Debug, Deserialize)]
struct Prov {
    page_no: u32,
    bbox: DoclingBox,
}

#[derive(Debug, Deserialize)]
struct TextItem {
    label: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    level: Option<u8>,
    #[serde(default)]
    marker: Option<String>,
    #[serde(default)]
    content_layer: Option<String>,
    #[serde(default)]
    prov: Vec<Prov>,
    #[serde(default)]
    children: Vec<RefItem>,
}

#[derive(Debug, Deserialize)]
struct TableCellItem {
    #[serde(default)]
    text: String,
    start_row_offset_idx: usize,
    end_row_offset_idx: usize,
    start_col_offset_idx: usize,
    end_col_offset_idx: usize,
}

#[derive(Debug, Default, Deserialize)]
struct TableData {
    #[serde(default)]
    num_rows: usize,
    #[serde(default)]
    num_cols: usize,
    #[serde(default)]
    table_cells: Vec<TableCellItem>,
}

#[derive(Debug, Deserialize)]
struct TableItem {
    #[serde(default)]
    data: TableData,
    #[serde(default)]
    content_layer: Option<String>,
    #[serde(default)]
    prov: Vec<Prov>,
    #[serde(default)]
    children: Vec<RefItem>,
}

#[derive(Debug, Deserialize)]
struct DoclingDocument {
    #[serde(default)]
    body: Node,
    #[serde(default)]
    groups: Vec<Node>,
    #[serde(default)]
    texts: Vec<TextItem>,
    #[serde(default)]
    tables: Vec<TableItem>,
    #[serde(default)]
    pictures: Vec<Node>,
}

fn is_furniture(layer: Option<&String>) -> bool {
    layer.is_some_and(|layer| layer == "furniture")
}

fn is_page_furniture(item: &TextItem) -> bool {
    is_furniture(item.content_layer.as_ref())
        || matches!(item.label.as_str(), "page_header" | "page_footer")
}

/// A page header or footer that is only a page number: "3", "- 3 -", "第 3 頁", "Page 3 of 12".
static PAGE_NUMBER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:page|p\.?|第)?\s*[-–—(]?\s*\d+\s*[-–—)]?\s*頁?\s*(?:(?:of|/|共)\s*\d+\s*(?:頁|pages?)?)?$")
        .expect("page number pattern is valid")
});

/// Page header or footer text worth indexing: on scans and faxes it often carries the only
/// sender number or date on the page.
struct FurnitureLine {
    page_no: Option<u32>,
    footer: bool,
    text: String,
    bboxes: Vec<BBox>,
}

/// `SectionBuilder` plus the page headers and footers still waiting for their page. Headers go
/// before the page's body and footers after it, so both land in that page's chunk.
struct Sections<'a> {
    builder: &'a mut SectionBuilder,
    furniture: VecDeque<FurnitureLine>,
}

impl Sections<'_> {
    fn heading(&mut self, level: u8, text: &str) {
        self.builder.heading(level, text);
    }

    fn block(&mut self, text: &str, page_no: Option<u32>, bboxes: Vec<BBox>) {
        if let Some(page) = page_no {
            let due = |line: &FurnitureLine| {
                line.page_no
                    .is_some_and(|p| p < page || (p == page && !line.footer))
            };
            while self.furniture.front().is_some_and(due) {
                let Some(line) = self.furniture.pop_front() else {
                    break;
                };
                self.builder.block(&line.text, line.page_no, line.bboxes);
            }
        }
        self.builder.block(text, page_no, bboxes);
    }

    fn flush_furniture(&mut self) {
        for line in std::mem::take(&mut self.furniture) {
            self.builder.block(&line.text, line.page_no, line.bboxes);
        }
    }
}

fn provenance(prov: &[Prov]) -> (Option<u32>, Vec<BBox>) {
    let bboxes: Vec<BBox> = prov
        .iter()
        .map(|item| BBox {
            page_no: item.page_no,
            l: item.bbox.l,
            t: item.bbox.t,
            r: item.bbox.r,
            b: item.bbox.b,
            coord_origin: item.bbox.coord_origin.clone(),
        })
        .collect();
    (prov.first().map(|item| item.page_no), bboxes)
}

impl TableData {
    fn rows(&self) -> Vec<Vec<String>> {
        let mut grid = vec![vec![String::new(); self.num_cols]; self.num_rows];
        for cell in &self.table_cells {
            let rows = cell.start_row_offset_idx..cell.end_row_offset_idx;
            let cols = cell.start_col_offset_idx..cell.end_col_offset_idx;
            for row in grid.iter_mut().take(rows.end).skip(rows.start) {
                for slot in row.iter_mut().take(cols.end).skip(cols.start) {
                    slot.clone_from(&cell.text);
                }
            }
        }
        grid
    }
}

impl DoclingDocument {
    fn append_into(self, builder: &mut SectionBuilder, seen_furniture: &mut HashSet<String>) {
        let mut sections = Sections {
            builder,
            furniture: self.page_furniture(seen_furniture),
        };
        let mut visited = HashSet::new();
        self.walk(&self.body.children, &mut visited, &mut sections);
        sections.flush_furniture();
    }

    /// Page headers and footers in page order, headers first. Lone page numbers are dropped,
    /// and text repeated on later pages (running headers) is kept only where it first appears.
    fn page_furniture(&self, seen: &mut HashSet<String>) -> VecDeque<FurnitureLine> {
        let mut lines: Vec<FurnitureLine> = self
            .texts
            .iter()
            .filter(|item| is_page_furniture(item))
            .filter_map(|item| {
                let text = item.text.split_whitespace().collect::<Vec<_>>().join(" ");
                if text.is_empty() || PAGE_NUMBER.is_match(&text) {
                    return None;
                }
                let (page_no, bboxes) = provenance(&item.prov);
                Some(FurnitureLine {
                    page_no,
                    footer: item.label == "page_footer",
                    text,
                    bboxes,
                })
            })
            .collect();
        lines.sort_by_key(|line| (line.page_no.unwrap_or(u32::MAX), line.footer));
        lines.retain(|line| seen.insert(line.text.clone()));
        lines.into()
    }

    fn walk(&self, refs: &[RefItem], visited: &mut HashSet<String>, builder: &mut Sections<'_>) {
        for item in refs {
            if !visited.insert(item.reference.clone()) {
                continue;
            }
            let Some((collection, index)) = item
                .reference
                .strip_prefix("#/")
                .and_then(|path| path.split_once('/'))
                .and_then(|(collection, index)| Some((collection, index.parse::<usize>().ok()?)))
            else {
                continue;
            };
            match collection {
                "texts" => {
                    if let Some(text) = self.texts.get(index) {
                        self.visit_text(text, builder);
                        self.walk(&text.children, visited, builder);
                    }
                }
                "tables" => {
                    if let Some(table) = self.tables.get(index) {
                        if !is_furniture(table.content_layer.as_ref()) {
                            let (page_no, bboxes) = provenance(&table.prov);
                            builder.block(&markdown_table(&table.data.rows()), page_no, bboxes);
                        }
                        self.walk(&table.children, visited, builder);
                    }
                }
                "groups" => {
                    if let Some(group) = self.groups.get(index) {
                        self.walk(&group.children, visited, builder);
                    }
                }
                "pictures" => {
                    if let Some(picture) = self.pictures.get(index) {
                        self.walk(&picture.children, visited, builder);
                    }
                }
                _ => {}
            }
        }
    }

    fn visit_text(&self, item: &TextItem, builder: &mut Sections<'_>) {
        if is_page_furniture(item) {
            return; // placed by page_furniture
        }
        match item.label.as_str() {
            "title" => builder.heading(TITLE_LEVEL, &item.text),
            "section_header" => builder.heading(item.level.unwrap_or(1).max(1), &item.text),
            label => {
                let (page_no, bboxes) = provenance(&item.prov);
                let text = if label == "list_item" {
                    let marker = item
                        .marker
                        .as_deref()
                        .map(str::trim)
                        .filter(|marker| !marker.is_empty())
                        .unwrap_or("-");
                    format!("{marker} {}", item.text.trim())
                } else {
                    item.text.clone()
                };
                builder.block(&text, page_no, bboxes);
            }
        }
    }
}
