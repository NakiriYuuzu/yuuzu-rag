use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::Hash;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use reqwest::header::HeaderMap;
use secrecy::{ExposeSecret, SecretString};
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedMutexGuard, OwnedSemaphorePermit};
use uuid::Uuid;

use crate::config::{
    AppConfig, ComputeDevice, CustomApiRerankerConfig, DEFAULT_DOCLING_PAGE_BATCH_SIZE,
    DeviceProbe, DoclingOcrEngine, DoclingServeConfig, DoclingTableMode, DoclingVlmApiConfig,
    EmbeddingConfig, LlmConfig, LocalEmbeddingConfig, LocalRerankerConfig, OpenAiEmbeddingConfig,
    ParserConfig, RerankerConfig, ResolvedDevice, SparseConfig, ensure_allowed_origin,
    extra_header_names, parse_extra_headers_map, parse_http_url,
};
use crate::domain::{
    AclGroups, ChatRequest, ChatResponse, ChunkRecord, DeleteDocumentResponse,
    EmbeddingSettingsView, HealthResponse, HealthStatus, LimitsSettingsView, ListChunksQuery,
    ListChunksResponse, ListDocumentsResponse, ListKbsResponse, LlmSettingsView, ModelPreset,
    NonEmptyString, ParserSettingsView, PatchChunkRequest, PatchChunkResponse, ProviderHealth,
    QdrantSettingsView, RerankerSettingsView, RetrievalFilterSpec, RetrievalRequest,
    RetrievalResponse, RetrievedChunk, SettingsPresets, SettingsResponse, UpdateSettingsRequest,
    UpdateSettingsResponse, UploadDocumentResponse,
};
use crate::error::AppError;
use crate::filters::{extract_citations, filter_by_threshold};
use crate::parser::docling::DoclingServeParser;
use crate::parser::native::NativeParser;
use crate::parser::{DocIdMode, DocumentParser, EnrichRequest, enrich_chunks};
use crate::providers::{
    ChatLlm, ChatMessage, ChatRole, DenseEmbedder, ProviderFactory, RerankCandidate, Reranker,
};
use crate::resilience::{BreakerState, IngestGate};
use crate::sparse::{CjkSparseEmbedder, SparseVectorData};
use crate::store::{QdrantStore, UPSERT_BATCH};

pub const SERVICE_NAME: &str = "yuuzu-rag";
pub const NO_EVIDENCE_ANSWER: &str = "查無符合權限與相關度門檻的知識庫內容，無法回答此問題。";
pub const DEFAULT_TOP_K: usize = 5;
pub const MAX_TOP_K: usize = 50;
pub const MAX_CANDIDATE_K: usize = 200;
const MIN_CANDIDATE_K: usize = 20;
const DEFAULT_LIST_LIMIT: u32 = 20;
const MAX_LIST_LIMIT: u32 = 200;
const MAX_LIST_OFFSET: u32 = 10_000;
const DEFAULT_TEMPLATE_TYPE: &str = "general";
const MEMORY_BLOB_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;

const SYSTEM_PROMPT: &str = "你是企業知識庫問答助理。只能根據使用者提供的編號參考片段（例如 [1]、[2]）回答，禁止編造片段中未出現的資訊。每個引用的事實後方必須標註對應的片段編號，例如 [1]。若片段不足以回答，請直接說明無法回答。";

#[derive(Debug, Clone)]
pub struct DocumentFile {
    pub filename: String,
    pub bytes: Vec<u8>,
}

#[derive(Default)]
struct MemoryBlobCache {
    order: VecDeque<String>,
    entries: HashMap<String, Vec<u8>>,
    total_bytes: usize,
}

impl MemoryBlobCache {
    fn put(&mut self, doc_id: &str, bytes: &[u8]) {
        if bytes.len() > MEMORY_BLOB_LIMIT_BYTES {
            return;
        }
        self.remove(doc_id);
        while self.total_bytes.saturating_add(bytes.len()) > MEMORY_BLOB_LIMIT_BYTES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.len());
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes.len());
        self.order.push_back(doc_id.to_owned());
        self.entries.insert(doc_id.to_owned(), bytes.to_vec());
    }

    fn get(&self, doc_id: &str) -> Option<Vec<u8>> {
        self.entries.get(doc_id).cloned()
    }

    fn remove(&mut self, doc_id: &str) {
        if let Some(old) = self.entries.remove(doc_id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len());
            self.order.retain(|id| id != doc_id);
        }
    }
}

enum DocumentBlobStore {
    Disk(PathBuf),
    Memory(Mutex<MemoryBlobCache>),
}

impl DocumentBlobStore {
    fn new(dir: Option<PathBuf>) -> Self {
        match dir {
            Some(path) => Self::Disk(path),
            None => Self::Memory(Mutex::new(MemoryBlobCache::default())),
        }
    }

    fn mode_label(&self) -> &'static str {
        match self {
            Self::Disk(_) => "disk",
            Self::Memory(_) => "memory",
        }
    }

    fn blob_path(dir: &std::path::Path, doc_id: &str) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(doc_id.as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(68);
        for byte in digest {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex.push_str(".bin");
        dir.join(hex)
    }

    async fn put(&self, doc_id: &str, bytes: &[u8]) -> Result<(), AppError> {
        match self {
            Self::Disk(dir) => {
                let dir = dir.clone();
                let target = Self::blob_path(&dir, doc_id);
                let tmp = dir.join(format!("upload-{}.tmp", Uuid::new_v4()));
                let payload = bytes.to_vec();
                tokio::task::spawn_blocking(move || -> std::io::Result<()> {
                    std::fs::create_dir_all(&dir)?;
                    std::fs::write(&tmp, &payload)?;
                    if target.exists() {
                        let _ = std::fs::remove_file(&target);
                    }
                    std::fs::rename(&tmp, &target)?;
                    Ok(())
                })
                .await
                .map_err(|e| AppError::Internal(format!("blob store task failed: {e}")))?
                .map_err(|e| AppError::Internal(format!("cannot persist original document: {e}")))
            }
            Self::Memory(cache) => {
                cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .put(doc_id, bytes);
                Ok(())
            }
        }
    }

    async fn get(&self, doc_id: &str) -> Result<Option<Vec<u8>>, AppError> {
        match self {
            Self::Disk(dir) => {
                let path = Self::blob_path(dir, doc_id);
                tokio::task::spawn_blocking(move || match std::fs::read(&path) {
                    Ok(bytes) => Ok(Some(bytes)),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(err) => Err(err),
                })
                .await
                .map_err(|e| AppError::Internal(format!("blob read task failed: {e}")))?
                .map_err(|e| AppError::Internal(format!("cannot read original document: {e}")))
            }
            Self::Memory(cache) => Ok(cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(doc_id)),
        }
    }

    async fn delete(&self, doc_id: &str) {
        match self {
            Self::Disk(dir) => {
                let path = Self::blob_path(dir, doc_id);
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = std::fs::remove_file(&path);
                })
                .await;
            }
            Self::Memory(cache) => {
                cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .remove(doc_id);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct IngestRequest {
    pub kb_id: String,
    pub filename: String,
    pub bytes: Vec<u8>,
    pub acl_groups: AclGroups,
    pub template_type: Option<String>,
    pub effective_date: Option<String>,
    pub replace_existing: bool,
}

type LockKey = (String, String);
type LockTable<K> = Arc<Mutex<HashMap<K, Arc<tokio::sync::Mutex<()>>>>>;

struct KeyedLocks<K> {
    table: LockTable<K>,
}

impl<K> Default for KeyedLocks<K> {
    fn default() -> Self {
        Self {
            table: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

struct KeyedGuard<K: Eq + Hash> {
    table: LockTable<K>,
    key: K,
    lock: Arc<tokio::sync::Mutex<()>>,
    guard: Option<OwnedMutexGuard<()>>,
}

impl<K: Eq + Hash> Drop for KeyedGuard<K> {
    fn drop(&mut self) {
        self.guard.take();
        let mut table = self
            .table
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if Arc::strong_count(&self.lock) == 2 {
            table.remove(&self.key);
        }
    }
}

impl<K: Eq + Hash + Clone + Ord> KeyedLocks<K> {
    async fn lock(&self, key: K) -> KeyedGuard<K> {
        let lock = {
            let mut table = self
                .table
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Arc::clone(table.entry(key.clone()).or_default())
        };
        let guard = Arc::clone(&lock).lock_owned().await;
        KeyedGuard {
            table: Arc::clone(&self.table),
            key,
            lock,
            guard: Some(guard),
        }
    }

    async fn lock_all(&self, keys: impl IntoIterator<Item = K>) -> Vec<KeyedGuard<K>> {
        let mut guards = Vec::new();
        for key in keys.into_iter().collect::<BTreeSet<_>>() {
            guards.push(self.lock(key).await);
        }
        guards
    }
}

struct EngineRuntime {
    config: AppConfig,
    device: ResolvedDevice,
    store: Arc<QdrantStore>,
    parser: Arc<dyn DocumentParser>,
    sparse: Arc<CjkSparseEmbedder>,
    embedder: Arc<dyn DenseEmbedder>,
    reranker: Arc<dyn Reranker>,
    llm: Arc<dyn ChatLlm>,
}

pub struct RagEngine {
    runtime: RwLock<Arc<EngineRuntime>>,
    ingest_gate: IngestGate,
    // Lock hierarchy: always acquire `doc_locks` (level 1) before `filename_locks` (level 2).
    doc_locks: KeyedLocks<String>,
    filename_locks: KeyedLocks<LockKey>,
    blobs: DocumentBlobStore,
    settings_lock: tokio::sync::Mutex<()>,
}

fn build_parser(config: &AppConfig) -> Result<Arc<dyn DocumentParser>, AppError> {
    match &config.parser {
        ParserConfig::Native {
            max_chunk_chars,
            chunk_overlap_chars,
        } => Ok(Arc::new(NativeParser::new(
            *max_chunk_chars,
            *chunk_overlap_chars,
        ))),
        ParserConfig::DoclingServe(docling) => Ok(Arc::new(DoclingServeParser::new(
            docling,
            &config.resilience,
        )?)),
    }
}

fn device_label(device: ComputeDevice) -> &'static str {
    match device {
        ComputeDevice::Auto => "auto",
        ComputeDevice::Cpu => "cpu",
        ComputeDevice::Cuda => "cuda",
        ComputeDevice::Mps => "mps",
    }
}

fn required(value: &str, field: &str) -> Result<String, AppError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(AppError::BadRequest(format!("{field} must not be blank")));
    }
    Ok(trimmed.to_owned())
}

fn optional(value: Option<String>) -> Option<String> {
    value
        .map(|raw| raw.trim().to_owned())
        .filter(|raw| !raw.is_empty())
}

fn config_to_bad_request(error: AppError) -> AppError {
    match error {
        AppError::Config(message) => AppError::BadRequest(message),
        other => other,
    }
}

impl RagEngine {
    /// Builds every provider and fails fast when the Qdrant collection does not
    /// match the configured embedding dimension.
    pub async fn new(config: AppConfig) -> Result<Self, AppError> {
        let device = config.resolve_device(&DeviceProbe::detect())?;
        let providers = ProviderFactory::build(&config, device)?;
        let parser = build_parser(&config)?;
        let store = Arc::new(QdrantStore::connect(&config.qdrant)?);
        store
            .ensure_collection_ready(config.embedding.dim().get())
            .await?;
        let blobs = DocumentBlobStore::new(config.document_store_dir.clone());
        let ingest_gate = IngestGate::new(config.limits.max_concurrent_ingest);
        let runtime = EngineRuntime {
            sparse: Arc::new(CjkSparseEmbedder::new(config.sparse)),
            device,
            store,
            parser,
            embedder: providers.embedder,
            reranker: providers.reranker,
            llm: providers.llm,
            config,
        };
        Ok(Self {
            runtime: RwLock::new(Arc::new(runtime)),
            ingest_gate,
            doc_locks: KeyedLocks::default(),
            filename_locks: KeyedLocks::default(),
            blobs,
            settings_lock: tokio::sync::Mutex::new(()),
        })
    }

    fn runtime(&self) -> Arc<EngineRuntime> {
        self.runtime
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn config(&self) -> AppConfig {
        self.runtime().config.clone()
    }

    pub fn store(&self) -> Arc<QdrantStore> {
        Arc::clone(&self.runtime().store)
    }

    async fn sparse_many(
        rt: &EngineRuntime,
        texts: Arc<Vec<String>>,
    ) -> Result<Vec<SparseVectorData>, AppError> {
        let total_bytes: usize = texts.iter().map(String::len).sum();
        if rt.sparse.is_fast_inline() && total_bytes <= 16 * 1024 {
            return Ok(texts.iter().map(|text| rt.sparse.embed(text)).collect());
        }
        let sparse = Arc::clone(&rt.sparse);
        tokio::task::spawn_blocking(move || {
            if texts.len() >= 64 {
                let workers = std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
                    .min(texts.len() / 16)
                    .max(1);
                if workers > 1 {
                    let chunk_size = texts.len().div_ceil(workers);
                    let mut out = vec![SparseVectorData::default(); texts.len()];
                    std::thread::scope(|scope| {
                        for (src, dst) in texts.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
                            let embedder = *sparse;
                            scope.spawn(move || {
                                for (text, slot) in src.iter().zip(dst.iter_mut()) {
                                    *slot = embedder.embed(text);
                                }
                            });
                        }
                    });
                    return out;
                }
            }
            texts.iter().map(|text| sparse.embed(text)).collect()
        })
        .await
        .map_err(|e| AppError::Internal(format!("sparse embedding task failed: {e}")))
    }

    async fn sparse_one(rt: &EngineRuntime, text: &str) -> Result<SparseVectorData, AppError> {
        if rt.sparse.is_fast_inline() && text.len() <= 16 * 1024 {
            return Ok(rt.sparse.embed(text));
        }
        let mut vectors = Self::sparse_many(rt, Arc::new(vec![text.to_owned()])).await?;
        vectors
            .pop()
            .ok_or_else(|| AppError::Internal("sparse embedder returned no vector".to_owned()))
    }

    async fn embed_chunks(
        rt: &EngineRuntime,
        chunks: Vec<ChunkRecord>,
    ) -> Result<Vec<(ChunkRecord, Vec<f32>, SparseVectorData)>, AppError> {
        let texts: Arc<Vec<String>> =
            Arc::new(chunks.iter().map(|chunk| chunk.content.clone()).collect());
        let (sparse, dense) = tokio::try_join!(
            Self::sparse_many(rt, Arc::clone(&texts)),
            rt.embedder.embed_documents(&texts)
        )?;
        if dense.len() != chunks.len() || sparse.len() != chunks.len() {
            return Err(AppError::Internal(format!(
                "embedding count mismatch: {} chunks, {} dense, {} sparse",
                chunks.len(),
                dense.len(),
                sparse.len()
            )));
        }
        Ok(chunks
            .into_iter()
            .zip(dense)
            .zip(sparse)
            .map(|((chunk, dense), sparse)| (chunk, dense, sparse))
            .collect())
    }

    /// Takes an ingest slot without waiting; `429` with `Retry-After` when the gate is full.
    pub fn try_acquire_ingest_permit(&self) -> Result<OwnedSemaphorePermit, AppError> {
        self.ingest_gate.try_acquire()
    }

    pub async fn ingest_document(
        &self,
        request: IngestRequest,
    ) -> Result<UploadDocumentResponse, AppError> {
        let permit = self.try_acquire_ingest_permit()?;
        self.ingest_document_with_permit(request, permit).await
    }

    /// Ingests under a slot the caller already holds, e.g. one taken before the
    /// upload body was read.
    pub async fn ingest_document_with_permit(
        &self,
        request: IngestRequest,
        _permit: OwnedSemaphorePermit,
    ) -> Result<UploadDocumentResponse, AppError> {
        let rt = self.runtime();
        let kb_id = required(&request.kb_id, "kb_id")?;
        let filename = required(&request.filename, "filename")?;
        if request.bytes.is_empty() {
            return Err(AppError::BadRequest("uploaded file is empty".to_owned()));
        }
        let template_type =
            optional(request.template_type).unwrap_or_else(|| DEFAULT_TEMPLATE_TYPE.to_owned());
        let effective_date = optional(request.effective_date);

        let raw = rt.parser.parse(&filename, &request.bytes).await?;
        let mode = if request.replace_existing {
            DocIdMode::Replace
        } else {
            DocIdMode::Versioned {
                upload_id: Uuid::new_v4(),
            }
        };
        let enriched = enrich_chunks(
            raw,
            &EnrichRequest {
                kb_id: &kb_id,
                filename: &filename,
                file_bytes: &request.bytes,
                acl_groups: &request.acl_groups,
                template_type: &template_type,
                effective_date: effective_date.as_deref(),
                mode,
            },
        )?;
        if enriched.chunks.is_empty() {
            return Err(AppError::BadRequest(format!(
                "{filename:?} contains no extractable text"
            )));
        }
        // Acquire level-1 `doc_lock` before level-2 `filename_lock` so
        // concurrent `delete_document(doc_id)` cannot race mid-ingest.
        let _doc_lock = self.doc_locks.lock(enriched.doc_id.clone()).await;
        let _file_lock = self
            .filename_locks
            .lock((kb_id.clone(), filename.clone()))
            .await;

        let chunk_ids: Vec<Uuid> = enriched
            .chunks
            .iter()
            .map(|chunk| chunk.metadata.chunk_id)
            .collect();
        let mut items = Self::embed_chunks(&rt, enriched.chunks).await?;
        let multi_batch = items.len() > UPSERT_BATCH;
        let stage_new_doc = multi_batch && !rt.store.document_exists(&enriched.doc_id).await?;
        if stage_new_doc {
            for (record, _, _) in &mut items {
                record.metadata.enabled = false;
            }
        }
        if let Err(error) = rt.store.upsert_chunks(&items).await {
            if stage_new_doc {
                let _ = rt.store.delete_document(&enriched.doc_id).await;
            }
            return Err(error);
        }
        if stage_new_doc
            && let Err(error) = rt.store.set_document_enabled(&enriched.doc_id, true).await
        {
            let _ = rt.store.delete_document(&enriched.doc_id).await;
            return Err(error);
        }
        let replaced_chunk_count = if request.replace_existing {
            rt.store
                .delete_stale_filename_chunks(&kb_id, &filename, &chunk_ids)
                .await?
        } else {
            0
        };
        self.blobs.put(&enriched.doc_id, &request.bytes).await?;
        Ok(UploadDocumentResponse {
            kb_id,
            doc_id: enriched.doc_id,
            filename,
            source_hash: enriched.source_hash,
            chunk_count: chunk_ids.len(),
            replaced_chunk_count,
            parser: rt.parser.kind().to_owned(),
        })
    }

    pub async fn retrieve(
        &self,
        request: &RetrievalRequest,
    ) -> Result<RetrievalResponse, AppError> {
        let rt = self.runtime();
        let top_k = request.top_k.unwrap_or(DEFAULT_TOP_K);
        if !(1..=MAX_TOP_K).contains(&top_k) {
            return Err(AppError::BadRequest(format!(
                "top_k must be within 1..={MAX_TOP_K}, got {top_k}"
            )));
        }
        let candidate_k = request
            .candidate_k
            .unwrap_or_else(|| (top_k * 4).max(MIN_CANDIDATE_K))
            .max(top_k);
        if candidate_k > MAX_CANDIDATE_K {
            return Err(AppError::BadRequest(format!(
                "candidate_k must not exceed {MAX_CANDIDATE_K}, got {candidate_k}"
            )));
        }
        let threshold = request
            .score_threshold
            .unwrap_or_else(|| rt.reranker.default_score_threshold());
        if !threshold.is_finite() {
            return Err(AppError::BadRequest(
                "score_threshold must be a finite number".to_owned(),
            ));
        }
        let query = request.query.as_str();
        let spec = RetrievalFilterSpec::new(request.user_groups.clone(), request.kb_ids.clone());
        let chunks = if spec.is_empty_access() {
            Vec::new()
        } else {
            Self::search(&rt, query, &spec, top_k, candidate_k, threshold).await?
        };
        let suggest_expand_kb =
            !spec.is_empty_access() && spec.kb_scope.is_restricted_non_empty() && chunks.is_empty();
        Ok(RetrievalResponse {
            query: query.to_owned(),
            total_hits: chunks.len(),
            chunks,
            suggest_expand_kb,
        })
    }

    async fn search(
        rt: &EngineRuntime,
        query: &str,
        spec: &RetrievalFilterSpec,
        top_k: usize,
        candidate_k: usize,
        threshold: f32,
    ) -> Result<Vec<RetrievedChunk>, AppError> {
        let (sparse, dense) =
            tokio::try_join!(Self::sparse_one(rt, query), rt.embedder.embed_query(query))?;
        let hits = rt
            .store
            .hybrid_search(spec, dense, &sparse, candidate_k)
            .await?;
        if hits.is_empty() {
            return Ok(Vec::new());
        }
        let candidates: Vec<RerankCandidate<'_>> = hits
            .iter()
            .map(|(record, score)| RerankCandidate {
                text: &record.content,
                score: *score,
            })
            .collect();
        let ranked = rt.reranker.rerank(query, &candidates, top_k).await?;
        let mut chunks = ranked
            .into_iter()
            .map(|hit| {
                let (record, _) = hits.get(hit.index).ok_or_else(|| {
                    AppError::Internal(format!("reranker returned unknown index {}", hit.index))
                })?;
                Ok(RetrievedChunk {
                    score: hit.score,
                    content: record.content.clone(),
                    metadata: record.metadata.clone(),
                })
            })
            .collect::<Result<Vec<_>, AppError>>()?;
        chunks = filter_by_threshold(chunks, threshold);
        chunks.truncate(top_k);
        Ok(chunks)
    }

    pub async fn chat(&self, request: &ChatRequest) -> Result<ChatResponse, AppError> {
        let rt = self.runtime();
        let retrieval = self
            .retrieve(&RetrievalRequest {
                query: request.query.clone(),
                user_groups: request.user_groups.clone(),
                kb_ids: request.kb_ids.clone(),
                top_k: request.top_k,
                score_threshold: request.score_threshold,
                candidate_k: None,
            })
            .await?;
        if retrieval.chunks.is_empty() {
            return Ok(ChatResponse {
                answer: NO_EVIDENCE_ANSWER.to_owned(),
                citations: Vec::new(),
                retrieved_count: 0,
                llm_called: false,
                suggest_expand_kb: retrieval.suggest_expand_kb,
            });
        }
        let context = retrieval
            .chunks
            .iter()
            .enumerate()
            .map(|(position, chunk)| {
                let meta = &chunk.metadata;
                let page = meta
                    .page_no
                    .map(|page| format!("，第 {page} 頁"))
                    .unwrap_or_default();
                format!(
                    "[{}] 來源: {}{page}\n{}",
                    position + 1,
                    meta.filename,
                    chunk.content
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let messages = [
            ChatMessage::new(ChatRole::System, SYSTEM_PROMPT),
            ChatMessage::new(
                ChatRole::User,
                format!("參考片段：\n{context}\n\n問題：{}", request.query.as_str()),
            ),
        ];
        let answer = rt.llm.complete(&messages).await?;
        let citations = extract_citations(&answer, &retrieval.chunks);
        Ok(ChatResponse {
            answer,
            citations,
            retrieved_count: retrieval.chunks.len(),
            llm_called: true,
            suggest_expand_kb: retrieval.suggest_expand_kb,
        })
    }

    pub async fn list_chunks(
        &self,
        kb_id: &str,
        query: &ListChunksQuery,
    ) -> Result<ListChunksResponse, AppError> {
        let rt = self.runtime();
        let kb_id = required(kb_id, "kb_id")?;
        let limit = query.limit.unwrap_or(DEFAULT_LIST_LIMIT);
        if !(1..=MAX_LIST_LIMIT).contains(&limit) {
            return Err(AppError::BadRequest(format!(
                "limit must be within 1..={MAX_LIST_LIMIT}, got {limit}"
            )));
        }
        let offset = query.offset.unwrap_or(0);
        if offset > MAX_LIST_OFFSET {
            return Err(AppError::BadRequest(format!(
                "offset must be within 0..={MAX_LIST_OFFSET}, got {offset}"
            )));
        }
        let doc_id = optional(query.doc_id.clone());
        let (items, has_more) = rt
            .store
            .list_chunks(&kb_id, doc_id.as_deref(), limit as usize, offset as usize)
            .await?;
        Ok(ListChunksResponse {
            kb_id,
            items,
            limit,
            offset,
            has_more,
        })
    }

    pub async fn list_kbs(&self) -> Result<ListKbsResponse, AppError> {
        let rt = self.runtime();
        Ok(ListKbsResponse {
            kbs: rt.store.list_kbs().await?,
        })
    }

    pub async fn list_documents(&self, kb_id: &str) -> Result<ListDocumentsResponse, AppError> {
        let rt = self.runtime();
        let kb_id = required(kb_id, "kb_id")?;
        let documents = rt.store.list_kb_documents(&kb_id).await?;
        Ok(ListDocumentsResponse { kb_id, documents })
    }

    pub async fn get_document_file(&self, doc_id: &str) -> Result<DocumentFile, AppError> {
        let rt = self.runtime();
        let doc_id = required(doc_id, "doc_id")?;
        let filenames = rt.store.list_document_filenames(&doc_id).await?;
        let Some((_, filename)) = filenames.into_iter().next() else {
            return Err(AppError::NotFound(format!(
                "document {doc_id} does not exist"
            )));
        };
        let bytes = self.blobs.get(&doc_id).await?.ok_or_else(|| {
            AppError::NotFound(format!(
                "original file for document {doc_id} is not stored on this instance"
            ))
        })?;
        Ok(DocumentFile { filename, bytes })
    }

    pub async fn patch_chunk(
        &self,
        chunk_id: Uuid,
        request: PatchChunkRequest,
    ) -> Result<PatchChunkResponse, AppError> {
        if request.is_empty() {
            return Err(AppError::BadRequest(
                "provide at least one of content, enabled or acl_groups".to_owned(),
            ));
        }
        let rt = self.runtime();
        let (_lock, mut chunk) = self.lock_and_reload_chunk(&rt, chunk_id).await?;
        let new_content = request
            .content
            .map(|content| content.into_inner())
            .filter(|content| *content != chunk.content);
        if let Some(enabled) = request.enabled {
            chunk.metadata.enabled = enabled;
        }
        if let Some(groups) = &request.acl_groups {
            chunk.metadata.acl_groups = groups.as_slice().to_vec();
        }
        let Some(content) = new_content else {
            rt.store
                .patch_chunk_payload(
                    chunk_id,
                    request.enabled,
                    request.acl_groups.as_ref().map(AclGroups::as_slice),
                )
                .await?;
            return Ok(PatchChunkResponse {
                chunk,
                reembedded: false,
            });
        };
        chunk.content = content;
        let items = Self::embed_chunks(&rt, vec![chunk.clone()]).await?;
        rt.store.upsert_chunks(&items).await?;
        Ok(PatchChunkResponse {
            chunk,
            reembedded: true,
        })
    }

    async fn lock_and_reload_chunk(
        &self,
        rt: &EngineRuntime,
        chunk_id: Uuid,
    ) -> Result<(KeyedGuard<LockKey>, ChunkRecord), AppError> {
        let missing = || AppError::NotFound(format!("chunk {chunk_id} does not exist"));
        let located = rt.store.get_chunk(chunk_id).await?.ok_or_else(missing)?;
        let lock = self
            .filename_locks
            .lock((located.metadata.kb_id, located.metadata.filename))
            .await;
        let chunk = rt.store.get_chunk(chunk_id).await?.ok_or_else(missing)?;
        Ok((lock, chunk))
    }

    pub async fn delete_document(&self, doc_id: &str) -> Result<DeleteDocumentResponse, AppError> {
        let rt = self.runtime();
        let doc_id = required(doc_id, "doc_id")?;
        let _doc_lock = self.doc_locks.lock(doc_id.clone()).await;
        let _locks = self
            .filename_locks
            .lock_all(rt.store.list_document_filenames(&doc_id).await?)
            .await;
        let deleted_chunks = rt.store.delete_document(&doc_id).await?;
        self.blobs.delete(&doc_id).await;
        Ok(DeleteDocumentResponse {
            doc_id,
            deleted_chunks,
        })
    }

    pub fn settings(&self) -> SettingsResponse {
        let rt = self.runtime();
        let probe = DeviceProbe::detect();
        settings_view(&rt.config, rt.device, &probe, self.blobs.mode_label())
    }

    pub async fn update_settings(
        &self,
        request: UpdateSettingsRequest,
    ) -> Result<UpdateSettingsResponse, AppError> {
        let _guard = self.settings_lock.lock().await;
        let current = self.runtime();
        let mut next = current.config.clone();
        apply_settings_update(&mut next, &request).map_err(config_to_bad_request)?;

        let probe = DeviceProbe::detect();
        let next_device = next.resolve_device(&probe).map_err(config_to_bad_request)?;
        let device_changed = next_device != current.device;

        let llm_changed = !llm_config_eq(&current.config.llm, &next.llm);
        let embed_changed = device_changed
            || !embedding_config_eq(&current.config.embedding, &next.embedding)
            || current.config.limits.query_embed_cache_capacity
                != next.limits.query_embed_cache_capacity;
        let rerank_changed =
            device_changed || !reranker_config_eq(&current.config.reranker, &next.reranker);
        let parser_changed = !parser_config_eq(&current.config.parser, &next.parser);
        let sparse_changed = current.config.sparse != next.sparse;
        let store_changed = current.config.qdrant.collection != next.qdrant.collection;
        let dim_changed = current.config.embedding.dim() != next.embedding.dim();

        let mut reloaded = Vec::new();
        let llm = if llm_changed {
            reloaded.push("llm".to_owned());
            ProviderFactory::llm(&next).map_err(config_to_bad_request)?
        } else {
            Arc::clone(&current.llm)
        };
        let parser = if parser_changed {
            reloaded.push("parser".to_owned());
            build_parser(&next).map_err(config_to_bad_request)?
        } else {
            Arc::clone(&current.parser)
        };
        let sparse = if sparse_changed {
            reloaded.push("sparse".to_owned());
            Arc::new(CjkSparseEmbedder::new(next.sparse))
        } else {
            Arc::clone(&current.sparse)
        };
        let store = if store_changed {
            reloaded.push("qdrant".to_owned());
            Arc::new(QdrantStore::connect(&next.qdrant).map_err(config_to_bad_request)?)
        } else {
            Arc::clone(&current.store)
        };
        if store_changed || dim_changed {
            store
                .ensure_collection_ready(next.embedding.dim().get())
                .await
                .map_err(config_to_bad_request)?;
        }
        let embedder = if embed_changed {
            reloaded.push("embedding".to_owned());
            let cfg_clone = next.clone();
            tokio::task::spawn_blocking(move || ProviderFactory::embedder(&cfg_clone, next_device))
                .await
                .map_err(|e| AppError::Internal(format!("embedding reload task failed: {e}")))?
                .map_err(config_to_bad_request)?
        } else {
            Arc::clone(&current.embedder)
        };
        let reranker = if rerank_changed {
            reloaded.push("reranker".to_owned());
            let cfg_clone = next.clone();
            tokio::task::spawn_blocking(move || ProviderFactory::reranker(&cfg_clone, next_device))
                .await
                .map_err(|e| AppError::Internal(format!("reranker reload task failed: {e}")))?
                .map_err(config_to_bad_request)?
        } else {
            Arc::clone(&current.reranker)
        };
        if device_changed {
            reloaded.push("device".to_owned());
        }

        let view = settings_view(&next, next_device, &probe, self.blobs.mode_label());
        let next_rt = Arc::new(EngineRuntime {
            config: next,
            device: next_device,
            store,
            parser,
            sparse,
            embedder,
            reranker,
            llm,
        });
        *self
            .runtime
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = next_rt;
        Ok(UpdateSettingsResponse {
            settings: view,
            reloaded,
        })
    }

    pub async fn health(&self) -> HealthResponse {
        let rt = self.runtime();
        let qdrant = rt.store.health_check(rt.config.embedding.dim().get()).await;
        let provider = |role: &str, kind: &str, circuit: Option<BreakerState>| ProviderHealth {
            role: role.to_owned(),
            kind: kind.to_owned(),
            circuit,
        };
        let providers = vec![
            provider("parser", rt.parser.kind(), rt.parser.circuit_state()),
            provider("llm", rt.llm.kind(), rt.llm.circuit_state()),
            provider("embedding", rt.embedder.kind(), rt.embedder.circuit_state()),
            provider("sparse", rt.sparse.kind(), None),
            provider("reranker", rt.reranker.kind(), rt.reranker.circuit_state()),
        ];
        let status = if !qdrant.connected || !qdrant.dim_ok {
            HealthStatus::Error
        } else if providers
            .iter()
            .any(|p| p.circuit.is_some_and(|state| state != BreakerState::Closed))
        {
            HealthStatus::Degraded
        } else {
            HealthStatus::Ok
        };
        HealthResponse {
            status,
            service: SERVICE_NAME.to_owned(),
            requested_device: device_label(rt.config.compute_device).to_owned(),
            resolved_device: rt.device.as_str().to_owned(),
            local_models_compiled: cfg!(feature = "local-models"),
            qdrant,
            providers,
        }
    }
}

fn preset(id: &str, label: &str, provider: &str, dim: Option<usize>) -> ModelPreset {
    ModelPreset {
        id: id.to_owned(),
        label: label.to_owned(),
        provider: provider.to_owned(),
        dim,
    }
}

fn default_presets() -> SettingsPresets {
    SettingsPresets {
        llm_models: vec![
            preset(
                "yuuzu-local-stub",
                "Local Demo Stub LLM",
                "openai_compatible",
                None,
            ),
            preset(
                "gpt-4.1-mini",
                "OpenAI GPT-4.1 mini",
                "openai_compatible",
                None,
            ),
            preset("gpt-4.1", "OpenAI GPT-4.1", "openai_compatible", None),
            preset(
                "gemini-2.5-flash",
                "Google Gemini 2.5 Flash",
                "openai_compatible",
                None,
            ),
            preset(
                "command-a-03-2025",
                "Cohere Command A",
                "openai_compatible",
                None,
            ),
            preset(
                "gemma3:12b",
                "Ollama Gemma 3 12B",
                "openai_compatible",
                None,
            ),
        ],
        embedding_models: vec![
            preset(
                "ParaphraseMLMpnetBaseV2",
                "UKP Multilingual MPNet v2 (768, Local ONNX)",
                "local",
                Some(768),
            ),
            preset(
                "EmbeddingGemma300M",
                "Google EmbeddingGemma 300M (768, Local ONNX)",
                "local",
                Some(768),
            ),
            preset(
                "EmbeddingGemma300MQ",
                "Google EmbeddingGemma 300M Quantized (768, Local ONNX)",
                "local",
                Some(768),
            ),
            preset(
                "AllMiniLML6V2",
                "Sentence-Transformers MiniLM L6 v2 (384, Local ONNX)",
                "local",
                Some(384),
            ),
            preset(
                "text-embedding-3-small",
                "OpenAI text-embedding-3-small (1536)",
                "openai_compatible",
                Some(1536),
            ),
            preset(
                "text-embedding-3-large",
                "OpenAI text-embedding-3-large (3072)",
                "openai_compatible",
                Some(3072),
            ),
            preset(
                "gemini-embedding-001",
                "Google gemini-embedding-001 (3072)",
                "openai_compatible",
                Some(3072),
            ),
            preset(
                "embed-multilingual-v3.0",
                "Cohere embed-multilingual-v3.0 (1024)",
                "openai_compatible",
                Some(1024),
            ),
            preset(
                "voyage-3.5",
                "Voyage 3.5 (1024)",
                "openai_compatible",
                Some(1024),
            ),
        ],
        reranker_models: vec![
            preset(
                "jinaai/jina-reranker-v2-base-multilingual",
                "Jina Reranker v2 Multilingual (Local ONNX)",
                "local",
                None,
            ),
            preset(
                "jinaai/jina-reranker-v1-turbo-en",
                "Jina Reranker v1 Turbo EN (Local ONNX)",
                "local",
                None,
            ),
            preset("rerank-v3.5", "Cohere Rerank 3.5 (API)", "custom_api", None),
            preset(
                "jina-reranker-v2-base-multilingual",
                "Jina Reranker v2 Multilingual (API)",
                "custom_api",
                None,
            ),
        ],
        ocr_engines: vec![
            "nemotron_parse".to_owned(),
            "tesseract_best".to_owned(),
            "tesseract".to_owned(),
            "tesserocr".to_owned(),
            "ndlocr_lite".to_owned(),
            "easyocr".to_owned(),
            "granite_docling".to_owned(),
            "granite_vision".to_owned(),
            "smoldocling".to_owned(),
            "vlm_api".to_owned(),
            "hybrid".to_owned(),
            "ocrmac".to_owned(),
        ],
        ocr_models: vec![
            preset(
                "nemotron_parse",
                "NVIDIA Nemotron-3.5-Parse 0.631B (GPU 首選：橫排印刷·表格·拍照；直排頁自動改用 NDLOCR / 1.6GB VRAM；CPU 亦可用)",
                "gpu_cpu",
                None,
            ),
            preset(
                "tesseract_best",
                "Tesseract tessdata_best 浮點 LSTM (CPU，僅適合乾淨印刷件；手寫與模糊掃描效果差)",
                "cpu",
                None,
            ),
            preset(
                "tesseract",
                "Tesseract tessdata_fast (CPU 極速，適合乾淨列印掃描件)",
                "cpu",
                None,
            ),
            preset(
                "tesserocr",
                "libtesseract C++ 進程內引擎 (CPU 低開銷)",
                "cpu",
                None,
            ),
            preset(
                "ndlocr_lite",
                "日本國立國會圖書館 NDLOCR-Lite v2 ONNX (CPU 首選：含縱排漢字，輸出轉繁體字形，速度約 tesseract_best 的 2.8 倍)",
                "cpu",
                None,
            ),
            preset(
                "easyocr",
                "EasyOCR CRAFT+CRNN (GPU / CPU 經典多語 OCR)",
                "gpu_cpu",
                None,
            ),
            preset(
                "granite_docling",
                "IBM Granite-Docling 258M (Docling VLM 管線，輕量 0.9GB VRAM)",
                "vlm_local",
                None,
            ),
            preset(
                "granite_vision",
                "IBM Granite-Vision 3.3 2B (Docling VLM 管線，圖表與英文文件)",
                "vlm_local",
                None,
            ),
            preset(
                "smoldocling",
                "SmolDocling 256M (Docling VLM 管線，英文科技論文與公式)",
                "vlm_local",
                None,
            ),
            preset(
                "vlm_api",
                "OpenAI 相容 Vision LLM OCR (Gemini / GPT / Mistral / Ollama / vLLM，0 本機 VRAM；手寫·直排·低解析度最準)",
                "vlm_api",
                None,
            ),
            preset(
                "hybrid",
                "本機優先＋難頁升級 VLM (GPU 用 Nemotron、CPU 用 NDLOCR 先讀；低信心頁才送 DOCLING_VLM_API_MODEL)",
                "vlm_api",
                None,
            ),
            preset(
                "ocrmac",
                "Apple Vision Framework (僅限 macOS 本機)",
                "macos",
                None,
            ),
        ],
        vlm_ocr_models: vec![
            preset(
                "gemini-2.5-flash",
                "Google Gemini 2.5 Flash (繁中手寫與複雜表格極強)",
                "vlm_api",
                None,
            ),
            preset(
                "gpt-4.1",
                "OpenAI GPT-4.1 (高精度多模態文件轉錄)",
                "vlm_api",
                None,
            ),
            preset(
                "gpt-4.1-mini",
                "OpenAI GPT-4.1 mini (高速低成本 VLM OCR)",
                "vlm_api",
                None,
            ),
            preset(
                "mistral-small-2506",
                "Mistral Small 3.2 Vision (法國非中系開源權重)",
                "vlm_api",
                None,
            ),
            preset(
                "gemma3:12b",
                "Ollama Gemma 3 12B (地端 CPU/GPU 多模態)",
                "vlm_api",
                None,
            ),
            preset(
                "gemma3:4b",
                "Ollama Gemma 3 4B (地端輕量多模態)",
                "vlm_api",
                None,
            ),
            preset(
                "nvidia/Nemotron-3.5-Parse",
                "vLLM NVIDIA Nemotron-3.5-Parse (含 DFlash2 加速)",
                "vlm_api",
                None,
            ),
        ],
    }
}

fn settings_view(
    config: &AppConfig,
    device: ResolvedDevice,
    probe: &DeviceProbe,
    blob_mode: &'static str,
) -> SettingsResponse {
    let llm = match &config.llm {
        LlmConfig::OpenAiCompatible(cfg) => LlmSettingsView {
            provider: config.llm.kind().to_owned(),
            base_url: cfg.base_url.as_str().to_owned(),
            model: cfg.model.as_str().to_owned(),
            api_key_set: secret_set(cfg.api_key.as_ref()),
            temperature: cfg.temperature,
            timeout_secs: cfg.timeout.as_secs(),
            extra_header_names: extra_header_names(&cfg.extra_headers),
        },
    };
    let embedding = match &config.embedding {
        EmbeddingConfig::OpenAiCompatible(cfg) => EmbeddingSettingsView {
            provider: config.embedding.kind().to_owned(),
            model: cfg.model.as_str().to_owned(),
            dim: cfg.dim.get(),
            batch_size: cfg.batch_size.get(),
            base_url: Some(cfg.base_url.as_str().to_owned()),
            api_key_set: secret_set(cfg.api_key.as_ref()),
            cache_dir: None,
            send_dimensions: cfg.send_dimensions,
            extra_header_names: extra_header_names(&cfg.extra_headers),
        },
        EmbeddingConfig::Local(cfg) => EmbeddingSettingsView {
            provider: "local".to_owned(),
            model: cfg.model.as_str().to_owned(),
            dim: cfg.dim.get(),
            batch_size: cfg.batch_size.get(),
            base_url: None,
            api_key_set: false,
            cache_dir: cfg.cache_dir.as_ref().map(|p| p.display().to_string()),
            send_dimensions: false,
            extra_header_names: Vec::new(),
        },
    };
    let reranker = match &config.reranker {
        RerankerConfig::CustomApi(cfg) => RerankerSettingsView {
            provider: config.reranker.kind().to_owned(),
            model: Some(cfg.model.as_str().to_owned()),
            base_url: Some(cfg.base_url.as_str().to_owned()),
            api_key_set: cfg.api_key.is_some(),
            cache_dir: None,
            score_threshold: cfg.default_score_threshold,
            extra_header_names: extra_header_names(&cfg.extra_headers),
        },
        RerankerConfig::Local(cfg) => RerankerSettingsView {
            provider: "local".to_owned(),
            model: Some(cfg.model.as_str().to_owned()),
            base_url: None,
            api_key_set: false,
            cache_dir: cfg.cache_dir.as_ref().map(|p| p.display().to_string()),
            score_threshold: cfg.default_score_threshold,
            extra_header_names: Vec::new(),
        },
        RerankerConfig::None {
            default_score_threshold,
        } => RerankerSettingsView {
            provider: "none".to_owned(),
            model: None,
            base_url: None,
            api_key_set: false,
            cache_dir: None,
            score_threshold: *default_score_threshold,
            extra_header_names: Vec::new(),
        },
    };
    let parser = match &config.parser {
        ParserConfig::Native {
            max_chunk_chars,
            chunk_overlap_chars,
        } => ParserSettingsView {
            provider: "native".to_owned(),
            max_chunk_chars: *max_chunk_chars,
            chunk_overlap_chars: *chunk_overlap_chars,
            docling_url: None,
            docling_api_key_set: false,
            do_ocr: true,
            ocr_engine: "ndlocr_lite".to_owned(),
            ocr_lang: vec!["chi_tra".to_owned(), "eng".to_owned()],
            do_table_structure: true,
            table_mode: "accurate".to_owned(),
            docling_timeout_secs: 240,
            images_scale: None,
            hybrid_min_conf: None,
            page_batch_size: DEFAULT_DOCLING_PAGE_BATCH_SIZE,
            vlm_api_url: None,
            vlm_api_key_set: false,
            vlm_api_model: None,
            vlm_prompt: None,
            vlm_custom_provider: false,
            vlm_extra_header_names: Vec::new(),
        },
        ParserConfig::DoclingServe(cfg) => ParserSettingsView {
            provider: "docling_serve".to_owned(),
            max_chunk_chars: cfg.max_chunk_chars,
            chunk_overlap_chars: cfg.chunk_overlap_chars,
            docling_url: Some(cfg.base_url.as_str().to_owned()),
            docling_api_key_set: cfg.api_key.is_some(),
            do_ocr: cfg.do_ocr,
            ocr_engine: cfg.ocr_engine.as_str().to_owned(),
            ocr_lang: cfg.ocr_lang.clone(),
            do_table_structure: cfg.do_table_structure,
            table_mode: cfg.table_mode.as_str().to_owned(),
            docling_timeout_secs: cfg.timeout.as_secs(),
            images_scale: cfg.images_scale,
            hybrid_min_conf: cfg.hybrid_min_conf,
            page_batch_size: cfg.page_batch_size,
            vlm_api_url: cfg.vlm_api.as_ref().map(|v| v.url.as_str().to_owned()),
            vlm_api_key_set: cfg.vlm_api.as_ref().is_some_and(|v| v.api_key.is_some()),
            vlm_api_model: cfg.vlm_api.as_ref().map(|v| v.model.as_str().to_owned()),
            vlm_prompt: cfg.vlm_api.as_ref().and_then(|v| v.prompt.clone()),
            vlm_custom_provider: cfg.vlm_api.as_ref().is_some_and(|v| v.custom_provider),
            vlm_extra_header_names: cfg
                .vlm_api
                .as_ref()
                .map(|v| extra_header_names(&v.extra_headers))
                .unwrap_or_default(),
        },
    };
    SettingsResponse {
        compute_device: device_label(config.compute_device).to_owned(),
        resolved_device: device.as_str().to_owned(),
        local_models_compiled: probe.local_models,
        cuda_available: probe.cuda_usable(),
        mps_available: probe.mps_usable(),
        document_store_mode: blob_mode.to_owned(),
        llm,
        embedding,
        reranker,
        parser,
        sparse_provider: config.sparse.as_str().to_owned(),
        qdrant: QdrantSettingsView {
            url: config.qdrant.url.as_str().to_owned(),
            collection: config.qdrant.collection.as_str().to_owned(),
            api_key_set: config.qdrant.api_key.is_some(),
        },
        limits: LimitsSettingsView {
            query_embed_cache_capacity: config.limits.query_embed_cache_capacity,
            query_embed_cache_ttl_secs: config.limits.query_embed_cache_ttl.as_secs(),
            max_concurrent_ingest: config.limits.max_concurrent_ingest.get(),
            max_upload_bytes: config.limits.max_upload_bytes.get(),
        },
        presets: default_presets(),
    }
}

fn non_empty_model(var: &str, raw: &str) -> Result<NonEmptyString, AppError> {
    let model = NonEmptyString::new(raw)
        .ok_or_else(|| AppError::Config(format!("{var} must not be blank")))?;
    ensure_allowed_origin(var, model.as_str())?;
    Ok(model)
}

/// A model name for a provider; `custom_provider` skips the model-origin policy, as at startup.
fn provider_model(var: &str, raw: &str, custom_provider: bool) -> Result<NonEmptyString, AppError> {
    if custom_provider {
        NonEmptyString::new(raw).ok_or_else(|| AppError::Config(format!("{var} must not be blank")))
    } else {
        non_empty_model(var, raw)
    }
}

fn secret_set(key: Option<&SecretString>) -> bool {
    key.is_some_and(|key| !key.expose_secret().trim().is_empty())
}

fn extra_headers_update(
    var: &str,
    incoming: Option<&HashMap<String, String>>,
    existing: HeaderMap,
) -> Result<HeaderMap, AppError> {
    incoming.map_or(Ok(existing), |map| parse_extra_headers_map(var, map))
}

fn non_zero_usize(var: &str, value: usize) -> Result<NonZeroUsize, AppError> {
    NonZeroUsize::new(value)
        .ok_or_else(|| AppError::Config(format!("{var} must be greater than 0")))
}

fn optional_secret_update(
    incoming: Option<&str>,
    existing: Option<&SecretString>,
) -> Option<SecretString> {
    match incoming.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(SecretString::from(raw.to_owned())),
        None => existing.cloned(),
    }
}

fn required_secret_update(
    var: &str,
    incoming: Option<&str>,
    existing: Option<&SecretString>,
) -> Result<SecretString, AppError> {
    optional_secret_update(incoming, existing)
        .ok_or_else(|| AppError::Config(format!("{var} is required when using this provider")))
}

fn apply_settings_update(
    config: &mut AppConfig,
    req: &UpdateSettingsRequest,
) -> Result<(), AppError> {
    if let Some(ref raw_device) = req.compute_device {
        config.compute_device = raw_device
            .trim()
            .parse::<ComputeDevice>()
            .map_err(|e| AppError::Config(format!("COMPUTE_DEVICE={raw_device:?}: {e}")))?;
    }
    if let Some(ref raw_sparse) = req.sparse_provider {
        config.sparse = match raw_sparse.trim().to_ascii_lowercase().as_str() {
            "cjk_ngram" => SparseConfig::CjkNgram,
            "cjk_jieba" => SparseConfig::CjkJieba,
            other => {
                return Err(AppError::Config(format!(
                    "SPARSE_PROVIDER={other:?} is unsupported, expected cjk_ngram | cjk_jieba"
                )));
            }
        };
    }
    if let Some(ref collection) = req.qdrant_collection {
        config.qdrant.collection = NonEmptyString::new(collection)
            .ok_or_else(|| AppError::Config("QDRANT_COLLECTION must not be blank".to_owned()))?;
    }
    if let Some(capacity) = req.query_embed_cache_capacity {
        config.limits.query_embed_cache_capacity = capacity;
    }

    if let Some(ref llm_req) = req.llm {
        let LlmConfig::OpenAiCompatible(ref mut llm) = config.llm;
        if let Some(ref provider) = llm_req.provider {
            llm.custom_provider = match provider.trim().to_ascii_lowercase().as_str() {
                "openai_compatible" => false,
                "custom_provider" => true,
                other => {
                    return Err(AppError::Config(format!(
                        "LLM_PROVIDER={other:?} is unsupported, expected openai_compatible | custom_provider"
                    )));
                }
            };
        }
        if let Some(ref url) = llm_req.base_url {
            llm.base_url = parse_http_url("LLM_BASE_URL", url)?;
        }
        if let Some(ref key) = llm_req.api_key {
            let trimmed = key.trim();
            if !trimmed.is_empty() {
                llm.api_key = Some(SecretString::from(trimmed.to_owned()));
            }
        }
        if let Some(ref model) = llm_req.model {
            llm.model = provider_model("LLM_MODEL", model, llm.custom_provider)?;
        }
        if let Some(temp) = llm_req.temperature {
            if !temp.is_finite() || !(0.0..=2.0).contains(&temp) {
                return Err(AppError::Config(format!(
                    "LLM_TEMPERATURE must be within 0.0..=2.0, got {temp}"
                )));
            }
            llm.temperature = temp;
        }
        if let Some(secs) = llm_req.timeout_secs {
            if secs == 0 {
                return Err(AppError::Config(
                    "LLM_TIMEOUT_SECS must be greater than 0".to_owned(),
                ));
            }
            llm.timeout = Duration::from_secs(secs);
        }
        llm.extra_headers = extra_headers_update(
            "LLM_EXTRA_HEADERS",
            llm_req.extra_headers.as_ref(),
            llm.extra_headers.clone(),
        )?;
        if !llm.custom_provider {
            if !secret_set(llm.api_key.as_ref()) {
                return Err(AppError::Config(
                    "LLM_API_KEY is required when using this provider".to_owned(),
                ));
            }
            ensure_allowed_origin("LLM_MODEL", llm.model.as_str())?;
        }
    }

    if let Some(ref emb_req) = req.embedding {
        let target_provider = emb_req
            .provider
            .as_deref()
            .map(|p| p.trim().to_ascii_lowercase())
            .unwrap_or_else(|| config.embedding.kind().to_owned());
        let (
            cur_model,
            cur_dim,
            cur_batch,
            cur_url,
            cur_key,
            cur_cache,
            cur_send_dim,
            cur_to,
            cur_headers,
        ) = match &config.embedding {
            EmbeddingConfig::OpenAiCompatible(c) => (
                c.model.clone(),
                c.dim,
                c.batch_size,
                Some(c.base_url.clone()),
                c.api_key.clone(),
                None,
                c.send_dimensions,
                (c.connect_timeout, c.timeout),
                c.extra_headers.clone(),
            ),
            EmbeddingConfig::Local(c) => (
                c.model.clone(),
                c.dim,
                c.batch_size,
                None,
                None,
                c.cache_dir.clone(),
                false,
                (
                    Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
                    Duration::from_secs(60),
                ),
                HeaderMap::new(),
            ),
        };
        let custom_provider = target_provider == "custom_provider";
        let model = match emb_req.model.as_deref() {
            Some(raw) => provider_model("EMBEDDING_MODEL", raw, custom_provider)?,
            None => cur_model,
        };
        if !custom_provider {
            ensure_allowed_origin("EMBEDDING_MODEL", model.as_str())?;
        }
        let dim = match emb_req.dim {
            Some(val) => non_zero_usize("EMBEDDING_DIM", val)?,
            None => cur_dim,
        };
        let batch_size = match emb_req.batch_size {
            Some(val) => non_zero_usize("EMBEDDING_BATCH_SIZE", val)?,
            None => cur_batch,
        };
        config.embedding = match target_provider.as_str() {
            "local" => {
                if !cfg!(feature = "local-models") {
                    return Err(AppError::Config(
                        "EMBEDDING_PROVIDER=local requires building with --features local-models"
                            .to_owned(),
                    ));
                }
                let cache_dir = match emb_req.cache_dir.as_deref() {
                    Some(raw) if !raw.trim().is_empty() => Some(PathBuf::from(raw.trim())),
                    Some(_) => None,
                    None => cur_cache,
                };
                EmbeddingConfig::Local(LocalEmbeddingConfig {
                    model,
                    dim,
                    batch_size,
                    cache_dir,
                })
            }
            "openai_compatible" | "custom_provider" => {
                let base_url = match emb_req.base_url.as_deref() {
                    Some(raw) => parse_http_url("EMBEDDING_BASE_URL", raw)?,
                    None => cur_url.ok_or_else(|| {
                        AppError::Config(
                            "EMBEDDING_BASE_URL is required for openai_compatible".to_owned(),
                        )
                    })?,
                };
                let api_key = if custom_provider {
                    optional_secret_update(emb_req.api_key.as_deref(), cur_key.as_ref())
                } else {
                    Some(required_secret_update(
                        "EMBEDDING_API_KEY",
                        emb_req.api_key.as_deref(),
                        cur_key.as_ref(),
                    )?)
                };
                EmbeddingConfig::OpenAiCompatible(OpenAiEmbeddingConfig {
                    custom_provider,
                    base_url,
                    api_key,
                    model,
                    dim,
                    batch_size,
                    connect_timeout: cur_to.0,
                    timeout: cur_to.1,
                    send_dimensions: emb_req.send_dimensions.unwrap_or(cur_send_dim),
                    extra_headers: extra_headers_update(
                        "EMBEDDING_EXTRA_HEADERS",
                        emb_req.extra_headers.as_ref(),
                        cur_headers,
                    )?,
                })
            }
            other => {
                return Err(AppError::Config(format!(
                    "EMBEDDING_PROVIDER={other:?} is unsupported, expected local | openai_compatible | custom_provider"
                )));
            }
        };
    }

    if let Some(ref rr_req) = req.reranker {
        let target_provider = rr_req
            .provider
            .as_deref()
            .map(|p| p.trim().to_ascii_lowercase())
            .unwrap_or_else(|| config.reranker.kind().to_owned());
        let (cur_model, cur_url, cur_key, cur_cache, cur_threshold, cur_to, cur_headers) =
            match &config.reranker {
                RerankerConfig::CustomApi(c) => (
                    Some(c.model.clone()),
                    Some(c.base_url.clone()),
                    c.api_key.clone(),
                    None,
                    c.default_score_threshold,
                    (c.connect_timeout, c.timeout),
                    c.extra_headers.clone(),
                ),
                RerankerConfig::Local(c) => (
                    Some(c.model.clone()),
                    None,
                    None,
                    c.cache_dir.clone(),
                    c.default_score_threshold,
                    (
                        Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
                        Duration::from_secs(30),
                    ),
                    HeaderMap::new(),
                ),
                RerankerConfig::None {
                    default_score_threshold,
                } => (
                    None,
                    None,
                    None,
                    None,
                    *default_score_threshold,
                    (
                        Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
                        Duration::from_secs(30),
                    ),
                    HeaderMap::new(),
                ),
            };
        let threshold = rr_req.score_threshold.unwrap_or(cur_threshold);
        if !threshold.is_finite() {
            return Err(AppError::Config(
                "RERANKER_SCORE_THRESHOLD must be a finite number".to_owned(),
            ));
        }
        config.reranker = match target_provider.as_str() {
            "none" => RerankerConfig::None {
                default_score_threshold: threshold,
            },
            "local" => {
                if !cfg!(feature = "local-models") {
                    return Err(AppError::Config(
                        "RERANKER_PROVIDER=local requires building with --features local-models"
                            .to_owned(),
                    ));
                }
                let model = match rr_req.model.as_deref() {
                    Some(raw) => non_empty_model("RERANKER_MODEL", raw)?,
                    None => cur_model.ok_or_else(|| {
                        AppError::Config("RERANKER_MODEL is required for local reranker".to_owned())
                    })?,
                };
                let cache_dir = match rr_req.cache_dir.as_deref() {
                    Some(raw) if !raw.trim().is_empty() => Some(PathBuf::from(raw.trim())),
                    Some(_) => None,
                    None => cur_cache,
                };
                RerankerConfig::Local(LocalRerankerConfig {
                    model,
                    cache_dir,
                    default_score_threshold: threshold,
                })
            }
            provider @ ("custom_api" | "custom_provider") => {
                let custom_provider = provider == "custom_provider";
                let model = match rr_req.model.as_deref() {
                    Some(raw) => provider_model("RERANKER_MODEL", raw, custom_provider)?,
                    None => cur_model.ok_or_else(|| {
                        AppError::Config(
                            "RERANKER_MODEL is required for custom_api reranker".to_owned(),
                        )
                    })?,
                };
                let base_url = match rr_req.base_url.as_deref() {
                    Some(raw) => parse_http_url("RERANKER_BASE_URL", raw)?,
                    None => cur_url.ok_or_else(|| {
                        AppError::Config(
                            "RERANKER_BASE_URL is required for custom_api reranker".to_owned(),
                        )
                    })?,
                };
                if !custom_provider {
                    ensure_allowed_origin("RERANKER_MODEL", model.as_str())?;
                }
                RerankerConfig::CustomApi(CustomApiRerankerConfig {
                    custom_provider,
                    base_url,
                    api_key: optional_secret_update(rr_req.api_key.as_deref(), cur_key.as_ref()),
                    model,
                    connect_timeout: cur_to.0,
                    timeout: cur_to.1,
                    default_score_threshold: threshold,
                    extra_headers: extra_headers_update(
                        "RERANKER_EXTRA_HEADERS",
                        rr_req.extra_headers.as_ref(),
                        cur_headers,
                    )?,
                })
            }
            other => {
                return Err(AppError::Config(format!(
                    "RERANKER_PROVIDER={other:?} is unsupported, expected local | custom_api | custom_provider | none"
                )));
            }
        };
    }

    if let Some(ref p_req) = req.parser {
        let target_provider = p_req
            .provider
            .as_deref()
            .map(|p| p.trim().to_ascii_lowercase())
            .unwrap_or_else(|| config.parser.kind().to_owned());
        let max_chunk_chars = p_req
            .max_chunk_chars
            .unwrap_or_else(|| config.parser.max_chunk_chars());
        let chunk_overlap_chars = p_req
            .chunk_overlap_chars
            .unwrap_or_else(|| config.parser.chunk_overlap_chars());
        if max_chunk_chars == 0 || chunk_overlap_chars >= max_chunk_chars {
            return Err(AppError::Config(format!(
                "PARSER_CHUNK_OVERLAP_CHARS ({chunk_overlap_chars}) must be smaller than PARSER_MAX_CHUNK_CHARS ({max_chunk_chars})"
            )));
        }
        config.parser = match target_provider.as_str() {
            "native" => ParserConfig::Native {
                max_chunk_chars,
                chunk_overlap_chars,
            },
            "docling_serve" => {
                let existing = match &config.parser {
                    ParserConfig::DoclingServe(cfg) => Some(cfg),
                    ParserConfig::Native { .. } => None,
                };
                let base_url = match p_req.docling_url.as_deref() {
                    Some(raw) => parse_http_url("DOCLING_SERVE_URL", raw)?,
                    None => existing.map(|c| c.base_url.clone()).ok_or_else(|| {
                        AppError::Config(
                            "DOCLING_SERVE_URL is required for docling_serve".to_owned(),
                        )
                    })?,
                };
                let ocr_engine = match p_req.ocr_engine.as_deref() {
                    Some(raw) => raw
                        .trim()
                        .parse::<DoclingOcrEngine>()
                        .map_err(AppError::Config)?,
                    None => existing
                        .map(|c| c.ocr_engine)
                        .unwrap_or(DoclingOcrEngine::Tesseract),
                };
                let table_mode = match p_req.table_mode.as_deref() {
                    Some(raw) => raw
                        .trim()
                        .parse::<DoclingTableMode>()
                        .map_err(AppError::Config)?,
                    None => existing
                        .map(|c| c.table_mode)
                        .unwrap_or(DoclingTableMode::Accurate),
                };
                let ocr_lang = match &p_req.ocr_lang {
                    Some(langs) => langs
                        .iter()
                        .map(|l| l.trim())
                        .filter(|l| !l.is_empty())
                        .map(str::to_owned)
                        .collect(),
                    None => existing
                        .map(|c| c.ocr_lang.clone())
                        .unwrap_or_else(|| vec!["chi_tra".to_owned(), "eng".to_owned()]),
                };
                let timeout_secs = p_req
                    .docling_timeout_secs
                    .unwrap_or_else(|| existing.map(|c| c.timeout.as_secs()).unwrap_or(240));
                if timeout_secs == 0 {
                    return Err(AppError::Config(
                        "DOCLING_TIMEOUT_SECS must be greater than 0".to_owned(),
                    ));
                }
                let do_ocr = p_req
                    .do_ocr
                    .unwrap_or_else(|| existing.map(|c| c.do_ocr).unwrap_or(true));
                let images_scale = match p_req.images_scale {
                    Some(scale) => {
                        if !scale.is_finite() || scale <= 0.0 || scale > 4.0 {
                            return Err(AppError::Config(format!(
                                "DOCLING_IMAGES_SCALE must be finite within (0.0, 4.0], got {scale}"
                            )));
                        }
                        Some(scale)
                    }
                    None => existing.and_then(|c| c.images_scale),
                };
                let hybrid_min_conf = match p_req.hybrid_min_conf {
                    Some(Some(conf)) => {
                        if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
                            return Err(AppError::Config(format!(
                                "DOCLING_HYBRID_MIN_CONF must be finite within 0.0..=1.0, got {conf}"
                            )));
                        }
                        Some(conf)
                    }
                    Some(None) => None,
                    None => existing.and_then(|c| c.hybrid_min_conf),
                };
                let page_batch_size = p_req.page_batch_size.unwrap_or_else(|| {
                    existing
                        .map(|c| c.page_batch_size)
                        .unwrap_or(DEFAULT_DOCLING_PAGE_BATCH_SIZE)
                });
                let existing_vlm = existing.and_then(|c| c.vlm_api.as_ref());
                let vlm_url = match p_req.vlm_api_url.as_deref().map(str::trim) {
                    Some(raw) if !raw.is_empty() => {
                        Some(parse_http_url("DOCLING_VLM_API_URL", raw)?)
                    }
                    Some(_) => None,
                    None => existing_vlm.map(|v| v.url.clone()),
                };
                let vlm_custom = p_req
                    .vlm_custom_provider
                    .unwrap_or_else(|| existing_vlm.is_some_and(|v| v.custom_provider));
                let vlm_model = match p_req.vlm_api_model.as_deref().map(str::trim) {
                    Some(raw) if !raw.is_empty() => {
                        Some(provider_model("DOCLING_VLM_API_MODEL", raw, vlm_custom)?)
                    }
                    Some(_) => None,
                    None => existing_vlm.map(|v| v.model.clone()),
                };
                if let Some(model) = vlm_model.as_ref().filter(|_| !vlm_custom) {
                    ensure_allowed_origin("DOCLING_VLM_API_MODEL", model.as_str())?;
                }
                let vlm_headers = extra_headers_update(
                    "DOCLING_VLM_EXTRA_HEADERS",
                    p_req.vlm_extra_headers.as_ref(),
                    existing_vlm
                        .map(|v| v.extra_headers.clone())
                        .unwrap_or_default(),
                )?;
                let vlm_key = optional_secret_update(
                    p_req.vlm_api_key.as_deref(),
                    existing_vlm.and_then(|v| v.api_key.as_ref()),
                );
                let vlm_prompt = match p_req.vlm_prompt.as_deref().map(str::trim) {
                    Some(raw) if !raw.is_empty() => Some(raw.to_owned()),
                    Some(_) => None,
                    None => existing_vlm.and_then(|v| v.prompt.clone()),
                };
                let vlm_api = match (vlm_url, vlm_model) {
                    (Some(url), Some(model)) => Some(DoclingVlmApiConfig {
                        url,
                        api_key: vlm_key,
                        model,
                        prompt: vlm_prompt,
                        custom_provider: vlm_custom,
                        extra_headers: vlm_headers,
                    }),
                    (url, model) if ocr_engine.uses_vlm_api() && do_ocr => {
                        if url.is_none() {
                            return Err(AppError::Config(
                                "DOCLING_VLM_API_URL is required when DOCLING_OCR_ENGINE=vlm_api or hybrid"
                                    .to_owned(),
                            ));
                        }
                        if model.is_none() {
                            return Err(AppError::Config(
                                "DOCLING_VLM_API_MODEL is required when DOCLING_OCR_ENGINE=vlm_api or hybrid"
                                    .to_owned(),
                            ));
                        }
                        None
                    }
                    _ => None,
                };
                ParserConfig::DoclingServe(Box::new(DoclingServeConfig {
                    base_url,
                    api_key: optional_secret_update(
                        p_req.docling_api_key.as_deref(),
                        existing.and_then(|c| c.api_key.as_ref()),
                    ),
                    connect_timeout: existing
                        .map(|c| c.connect_timeout)
                        .unwrap_or_else(|| Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS)),
                    timeout: Duration::from_secs(timeout_secs),
                    do_ocr,
                    ocr_engine,
                    ocr_lang,
                    do_table_structure: p_req
                        .do_table_structure
                        .unwrap_or_else(|| existing.map(|c| c.do_table_structure).unwrap_or(true)),
                    table_mode,
                    images_scale,
                    hybrid_min_conf,
                    page_batch_size,
                    vlm_api,
                    max_chunk_chars,
                    chunk_overlap_chars,
                }))
            }
            other => {
                return Err(AppError::Config(format!(
                    "PARSER_PROVIDER={other:?} is unsupported, expected native | docling_serve"
                )));
            }
        };
    }
    Ok(())
}

fn opt_secret_eq(a: Option<&SecretString>, b: Option<&SecretString>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.expose_secret() == y.expose_secret(),
        (None, None) => true,
        _ => false,
    }
}

fn llm_config_eq(a: &LlmConfig, b: &LlmConfig) -> bool {
    let (LlmConfig::OpenAiCompatible(x), LlmConfig::OpenAiCompatible(y)) = (a, b);
    x.custom_provider == y.custom_provider
        && x.base_url == y.base_url
        && opt_secret_eq(x.api_key.as_ref(), y.api_key.as_ref())
        && x.model == y.model
        && x.temperature.to_bits() == y.temperature.to_bits()
        && x.timeout == y.timeout
        && x.extra_headers == y.extra_headers
}

fn embedding_config_eq(a: &EmbeddingConfig, b: &EmbeddingConfig) -> bool {
    match (a, b) {
        (EmbeddingConfig::Local(x), EmbeddingConfig::Local(y)) => {
            x.model == y.model
                && x.dim == y.dim
                && x.batch_size == y.batch_size
                && x.cache_dir == y.cache_dir
        }
        (EmbeddingConfig::OpenAiCompatible(x), EmbeddingConfig::OpenAiCompatible(y)) => {
            x.custom_provider == y.custom_provider
                && x.base_url == y.base_url
                && opt_secret_eq(x.api_key.as_ref(), y.api_key.as_ref())
                && x.model == y.model
                && x.dim == y.dim
                && x.batch_size == y.batch_size
                && x.send_dimensions == y.send_dimensions
                && x.extra_headers == y.extra_headers
        }
        _ => false,
    }
}

fn reranker_config_eq(a: &RerankerConfig, b: &RerankerConfig) -> bool {
    match (a, b) {
        (RerankerConfig::Local(x), RerankerConfig::Local(y)) => {
            x.model == y.model
                && x.cache_dir == y.cache_dir
                && x.default_score_threshold.to_bits() == y.default_score_threshold.to_bits()
        }
        (RerankerConfig::CustomApi(x), RerankerConfig::CustomApi(y)) => {
            x.custom_provider == y.custom_provider
                && x.base_url == y.base_url
                && opt_secret_eq(x.api_key.as_ref(), y.api_key.as_ref())
                && x.model == y.model
                && x.default_score_threshold.to_bits() == y.default_score_threshold.to_bits()
                && x.extra_headers == y.extra_headers
        }
        (
            RerankerConfig::None {
                default_score_threshold: x,
            },
            RerankerConfig::None {
                default_score_threshold: y,
            },
        ) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

fn parser_config_eq(a: &ParserConfig, b: &ParserConfig) -> bool {
    match (a, b) {
        (
            ParserConfig::Native {
                max_chunk_chars: am,
                chunk_overlap_chars: ao,
            },
            ParserConfig::Native {
                max_chunk_chars: bm,
                chunk_overlap_chars: bo,
            },
        ) => am == bm && ao == bo,
        (ParserConfig::DoclingServe(x), ParserConfig::DoclingServe(y)) => {
            x.base_url == y.base_url
                && opt_secret_eq(x.api_key.as_ref(), y.api_key.as_ref())
                && x.timeout == y.timeout
                && x.do_ocr == y.do_ocr
                && x.ocr_engine == y.ocr_engine
                && x.ocr_lang == y.ocr_lang
                && x.do_table_structure == y.do_table_structure
                && x.table_mode == y.table_mode
                && x.images_scale.map(f32::to_bits) == y.images_scale.map(f32::to_bits)
                && x.hybrid_min_conf.map(f32::to_bits) == y.hybrid_min_conf.map(f32::to_bits)
                && x.page_batch_size == y.page_batch_size
                && vlm_api_eq(x.vlm_api.as_ref(), y.vlm_api.as_ref())
                && x.max_chunk_chars == y.max_chunk_chars
                && x.chunk_overlap_chars == y.chunk_overlap_chars
        }
        _ => false,
    }
}

fn vlm_api_eq(a: Option<&DoclingVlmApiConfig>, b: Option<&DoclingVlmApiConfig>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => {
            x.url == y.url
                && opt_secret_eq(x.api_key.as_ref(), y.api_key.as_ref())
                && x.model == y.model
                && x.prompt == y.prompt
                && x.custom_provider == y.custom_provider
                && x.extra_headers == y.extra_headers
        }
        (None, None) => true,
        _ => false,
    }
}
