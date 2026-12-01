use std::collections::BTreeSet;
use std::fmt;
use std::ops::Deref;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize};
use uuid::Uuid;

use crate::error::AppError;
use crate::resilience::BreakerState;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct NonEmptyString(String);

impl NonEmptyString {
    pub fn new(value: impl Into<String>) -> Option<Self> {
        let value = value.into();
        let trimmed = value.trim();
        if trimmed.is_empty() {
            None
        } else if trimmed.len() == value.len() {
            Some(Self(value))
        } else {
            Some(Self(trimmed.to_owned()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl Deref for NonEmptyString {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NonEmptyString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for NonEmptyString {
    type Err = AppError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value).ok_or_else(|| AppError::BadRequest("value must not be blank".to_owned()))
    }
}

impl<'de> Deserialize<'de> for NonEmptyString {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("value must not be blank"))
    }
}

pub fn normalize_groups<I, S>(groups: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    groups
        .into_iter()
        .filter_map(|group| {
            let trimmed = group.as_ref().trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AclGroups(Vec<String>);

impl AclGroups {
    pub fn new<I, S>(groups: I) -> Result<Self, AppError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let normalized = normalize_groups(groups);
        if normalized.is_empty() {
            return Err(AppError::BadRequest(
                "acl_groups must contain at least one non-blank group".to_owned(),
            ));
        }
        Ok(Self(normalized))
    }

    pub fn parse_field(raw: &str) -> Result<Self, AppError> {
        let trimmed = raw.trim();
        if trimmed.starts_with('[') {
            let groups: Vec<String> = serde_json::from_str(trimmed).map_err(|e| {
                AppError::BadRequest(format!("acl_groups is not a JSON array of strings: {e}"))
            })?;
            Self::new(groups)
        } else {
            Self::new(trimmed.split(','))
        }
    }

    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    pub fn into_inner(self) -> Vec<String> {
        self.0
    }
}

impl<'de> Deserialize<'de> for AclGroups {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Vec::<String>::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub page_no: u32,
    pub l: f32,
    pub t: f32,
    pub r: f32,
    pub b: f32,
    pub coord_origin: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkMetadata {
    pub chunk_id: Uuid,
    pub kb_id: String,
    pub doc_id: String,
    pub filename: String,
    pub source_hash: String,
    pub acl_groups: Vec<String>,
    pub template_type: String,
    pub effective_date: Option<String>,
    pub chunk_index: u32,
    pub page_no: Option<u32>,
    pub headings: Vec<String>,
    pub bboxes: Vec<BBox>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub content: String,
    pub metadata: ChunkMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KbScope {
    AllAuthorized,
    Restricted(Vec<String>),
}

impl KbScope {
    pub fn from_request(kb_ids: Option<Vec<String>>) -> Self {
        match kb_ids {
            None => Self::AllAuthorized,
            Some(ids) => Self::Restricted(normalize_groups(ids)),
        }
    }

    pub fn is_restricted_non_empty(&self) -> bool {
        matches!(self, Self::Restricted(ids) if !ids.is_empty())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetrievalFilterSpec {
    pub user_groups: Vec<String>,
    pub kb_scope: KbScope,
}

impl RetrievalFilterSpec {
    pub fn new(user_groups: Vec<String>, kb_ids: Option<Vec<String>>) -> Self {
        Self {
            user_groups: normalize_groups(user_groups),
            kb_scope: KbScope::from_request(kb_ids),
        }
    }

    pub fn is_empty_access(&self) -> bool {
        let groups_empty = normalize_groups(&self.user_groups).is_empty();
        let scope_empty =
            matches!(&self.kb_scope, KbScope::Restricted(ids) if normalize_groups(ids).is_empty());
        groups_empty || scope_empty
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CitationItem {
    pub index: u32,
    pub chunk_id: Uuid,
    pub kb_id: String,
    pub doc_id: String,
    pub filename: String,
    pub page_no: Option<u32>,
    pub bboxes: Vec<BBox>,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HealthStatus {
    Ok,
    Degraded,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QdrantHealth {
    pub connected: bool,
    pub collection: String,
    pub expected_dim: usize,
    pub actual_dim: Option<usize>,
    pub dim_ok: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderHealth {
    pub role: String,
    pub kind: String,
    pub circuit: Option<BreakerState>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: HealthStatus,
    pub service: String,
    pub requested_device: String,
    pub resolved_device: String,
    pub local_models_compiled: bool,
    pub qdrant: QdrantHealth,
    pub providers: Vec<ProviderHealth>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadDocumentResponse {
    pub kb_id: String,
    pub doc_id: String,
    pub filename: String,
    pub source_hash: String,
    pub chunk_count: usize,
    pub replaced_chunk_count: u64,
    pub parser: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalRequest {
    pub query: NonEmptyString,
    pub user_groups: Vec<String>,
    #[serde(default)]
    pub kb_ids: Option<Vec<String>>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub score_threshold: Option<f32>,
    #[serde(default)]
    pub candidate_k: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub score: f32,
    pub content: String,
    pub metadata: ChunkMetadata,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalResponse {
    pub query: String,
    pub chunks: Vec<RetrievedChunk>,
    pub total_hits: usize,
    pub suggest_expand_kb: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub query: NonEmptyString,
    pub user_groups: Vec<String>,
    #[serde(default)]
    pub kb_ids: Option<Vec<String>>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub score_threshold: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    pub answer: String,
    pub citations: Vec<CitationItem>,
    pub retrieved_count: usize,
    pub llm_called: bool,
    pub suggest_expand_kb: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ListChunksQuery {
    #[serde(default)]
    pub doc_id: Option<String>,
    #[serde(default)]
    pub limit: Option<u32>,
    #[serde(default)]
    pub offset: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListChunksResponse {
    pub kb_id: String,
    pub items: Vec<ChunkRecord>,
    pub limit: u32,
    pub offset: u32,
    pub has_more: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PatchChunkRequest {
    #[serde(default)]
    pub content: Option<NonEmptyString>,
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub acl_groups: Option<AclGroups>,
}

impl PatchChunkRequest {
    pub fn is_empty(&self) -> bool {
        self.content.is_none() && self.enabled.is_none() && self.acl_groups.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchChunkResponse {
    pub chunk: ChunkRecord,
    pub reembedded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteDocumentResponse {
    pub doc_id: String,
    pub deleted_chunks: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KbSummary {
    pub kb_id: String,
    pub doc_count: u64,
    pub chunk_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListKbsResponse {
    pub kbs: Vec<KbSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentSummary {
    pub doc_id: String,
    pub filename: String,
    pub source_hash: String,
    pub chunk_count: u64,
    pub enabled_count: u64,
    pub acl_groups: Vec<String>,
    pub template_type: String,
    pub effective_date: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDocumentsResponse {
    pub kb_id: String,
    pub documents: Vec<DocumentSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmSettingsView {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub api_key_set: bool,
    pub temperature: f32,
    pub timeout_secs: u64,
    #[serde(default)]
    pub extra_header_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingSettingsView {
    pub provider: String,
    pub model: String,
    pub dim: usize,
    pub batch_size: usize,
    pub base_url: Option<String>,
    pub api_key_set: bool,
    pub cache_dir: Option<String>,
    pub send_dimensions: bool,
    #[serde(default)]
    pub extra_header_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankerSettingsView {
    pub provider: String,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api_key_set: bool,
    pub cache_dir: Option<String>,
    pub score_threshold: f32,
    #[serde(default)]
    pub extra_header_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParserSettingsView {
    pub provider: String,
    pub max_chunk_chars: usize,
    pub chunk_overlap_chars: usize,
    pub docling_url: Option<String>,
    pub docling_api_key_set: bool,
    pub do_ocr: bool,
    pub ocr_engine: String,
    pub ocr_lang: Vec<String>,
    pub do_table_structure: bool,
    pub table_mode: String,
    pub docling_timeout_secs: u64,
    #[serde(default)]
    pub images_scale: Option<f32>,
    #[serde(default)]
    pub hybrid_min_conf: Option<f32>,
    #[serde(default)]
    pub page_batch_size: usize,
    #[serde(default)]
    pub vlm_api_url: Option<String>,
    #[serde(default)]
    pub vlm_api_key_set: bool,
    #[serde(default)]
    pub vlm_api_model: Option<String>,
    #[serde(default)]
    pub vlm_prompt: Option<String>,
    #[serde(default)]
    pub vlm_custom_provider: bool,
    #[serde(default)]
    pub vlm_extra_header_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QdrantSettingsView {
    pub url: String,
    pub collection: String,
    pub api_key_set: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LimitsSettingsView {
    pub query_embed_cache_capacity: usize,
    pub query_embed_cache_ttl_secs: u64,
    pub max_concurrent_ingest: usize,
    pub max_upload_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPreset {
    pub id: String,
    pub label: String,
    pub provider: String,
    pub dim: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingsPresets {
    pub llm_models: Vec<ModelPreset>,
    pub embedding_models: Vec<ModelPreset>,
    pub reranker_models: Vec<ModelPreset>,
    pub ocr_engines: Vec<String>,
    #[serde(default)]
    pub ocr_models: Vec<ModelPreset>,
    #[serde(default)]
    pub vlm_ocr_models: Vec<ModelPreset>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettingsResponse {
    pub compute_device: String,
    pub resolved_device: String,
    pub local_models_compiled: bool,
    pub cuda_available: bool,
    pub mps_available: bool,
    pub document_store_mode: String,
    pub llm: LlmSettingsView,
    pub embedding: EmbeddingSettingsView,
    pub reranker: RerankerSettingsView,
    pub parser: ParserSettingsView,
    pub sparse_provider: String,
    pub qdrant: QdrantSettingsView,
    pub limits: LimitsSettingsView,
    pub presets: SettingsPresets,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UpdateLlmSettings {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub extra_headers: Option<std::collections::HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UpdateEmbeddingSettings {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub dim: Option<usize>,
    #[serde(default)]
    pub batch_size: Option<usize>,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub send_dimensions: Option<bool>,
    #[serde(default)]
    pub extra_headers: Option<std::collections::HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UpdateRerankerSettings {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub score_threshold: Option<f32>,
    #[serde(default)]
    pub extra_headers: Option<std::collections::HashMap<String, String>>,
}

fn deserialize_optional_nullable<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Deserialize::deserialize(deserializer).map(Some)
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UpdateParserSettings {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub max_chunk_chars: Option<usize>,
    #[serde(default)]
    pub chunk_overlap_chars: Option<usize>,
    #[serde(default)]
    pub docling_url: Option<String>,
    #[serde(default)]
    pub docling_api_key: Option<String>,
    #[serde(default)]
    pub do_ocr: Option<bool>,
    #[serde(default)]
    pub ocr_engine: Option<String>,
    #[serde(default)]
    pub ocr_lang: Option<Vec<String>>,
    #[serde(default)]
    pub do_table_structure: Option<bool>,
    #[serde(default)]
    pub table_mode: Option<String>,
    #[serde(default)]
    pub docling_timeout_secs: Option<u64>,
    #[serde(default)]
    pub images_scale: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_optional_nullable")]
    pub hybrid_min_conf: Option<Option<f32>>,
    #[serde(default)]
    pub page_batch_size: Option<usize>,
    #[serde(default)]
    pub vlm_api_url: Option<String>,
    #[serde(default)]
    pub vlm_api_key: Option<String>,
    #[serde(default)]
    pub vlm_api_model: Option<String>,
    #[serde(default)]
    pub vlm_prompt: Option<String>,
    #[serde(default)]
    pub vlm_custom_provider: Option<bool>,
    #[serde(default)]
    pub vlm_extra_headers: Option<std::collections::HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UpdateSettingsRequest {
    #[serde(default)]
    pub compute_device: Option<String>,
    #[serde(default)]
    pub llm: Option<UpdateLlmSettings>,
    #[serde(default)]
    pub embedding: Option<UpdateEmbeddingSettings>,
    #[serde(default)]
    pub reranker: Option<UpdateRerankerSettings>,
    #[serde(default)]
    pub parser: Option<UpdateParserSettings>,
    #[serde(default)]
    pub sparse_provider: Option<String>,
    #[serde(default)]
    pub qdrant_collection: Option<String>,
    #[serde(default)]
    pub query_embed_cache_capacity: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateSettingsResponse {
    pub settings: SettingsResponse,
    pub reloaded: Vec<String>,
}
