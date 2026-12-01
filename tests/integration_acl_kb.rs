use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::payload_index_params::IndexParams;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, Distance, FieldType,
    PayloadSchemaType, SparseVectorParamsBuilder, SparseVectorsConfigBuilder, VectorParamsBuilder,
    VectorsConfigBuilder,
};
use reqwest::StatusCode;
use reqwest::multipart::{Form, Part};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use uuid::Uuid;
use yuuzu_rag::AppError;
use yuuzu_rag::api;
use yuuzu_rag::config::{AppConfig, SparseConfig};
use yuuzu_rag::domain::{
    ChatResponse, ChunkRecord, DeleteDocumentResponse, DocumentSummary, HealthResponse,
    HealthStatus, KbSummary, ListChunksResponse, ListDocumentsResponse, ListKbsResponse,
    PatchChunkResponse, RetrievalResponse, SettingsResponse, UpdateSettingsResponse,
    UploadDocumentResponse,
};
use yuuzu_rag::engine::{NO_EVIDENCE_ANSWER, RagEngine};
use yuuzu_rag::error::ErrorBody;
use yuuzu_rag::sparse::CjkSparseEmbedder;

const DIM: usize = 32;
const FINANCE_PDF: &str = "財務退換貨規範_2026.pdf";
const HR_MD: &str = "人資請假辦法_2026.md";
const FINANCE_QUERY: &str = "RMA-2026 退換貨";
const MOCK_ANSWER: &str = "依據片段 [1] 回答，[99] 為越界編號。";

const HR_V1: &str = "# 人資請假辦法\n\n## 特休假\n\n員工到職滿半年享有特休假三日，特休假須於系統提前申請。\n\n| 年資 | 特休天數 |\n| --- | --- |\n| 半年 | 3 |\n| 一年 | 7 |\n\n## 病假\n\n病假一年內合計不得超過三十日，需檢附醫療證明。\n\n## 婚假\n\n員工結婚可請婚假八日。\n";
const HR_V2: &str = "# 人資請假辦法\n\n## 特休假\n\n員工到職滿半年享有特休假三日。\n";

/// Mock embedding markers: delay the response, emit an f32-overflowing coordinate, or fail with HTTP 500.
const SLOW_EMBED: &str = "SLOW-EMBED";
const SLOW_EMBED_DELAY: Duration = Duration::from_millis(1500);
const NON_FINITE: &str = "NONFINITE-1E39";
const HTTP_500: &str = "HTTP-500-PROBE";

fn qdrant_url() -> String {
    std::env::var("QDRANT_TEST_URL").unwrap_or_else(|_| "http://127.0.0.1:6334".to_owned())
}

fn qdrant() -> Qdrant {
    Qdrant::from_url(&qdrant_url())
        .skip_compatibility_check()
        .build()
        .expect("qdrant client")
}

fn unique_collection() -> String {
    format!("yuuzu_rag_test_{}", Uuid::new_v4().simple())
}

/// Runs `body` on its own task so the collection is dropped even when an assertion panics.
async fn with_collections<F, Fut>(count: usize, body: F)
where
    F: FnOnce(Vec<String>) -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    let names: Vec<String> = (0..count).map(|_| unique_collection()).collect();
    let outcome = tokio::spawn(body(names.clone())).await;
    let client = qdrant();
    for name in &names {
        if client.collection_exists(name).await.unwrap_or(false) {
            client
                .delete_collection(name)
                .await
                .expect("drop test collection");
        }
    }
    if let Err(error) = outcome {
        std::panic::resume_unwind(error.into_panic());
    }
}

// ------------------------------------------------------------------ mock provider

#[derive(Default)]
struct Counters {
    embedding_calls: AtomicUsize,
    chat_calls: AtomicUsize,
    rerank_calls: AtomicUsize,
}

#[derive(Clone)]
struct Mock {
    counters: Arc<Counters>,
    tokenizer: CjkSparseEmbedder,
}

impl Mock {
    fn tokens(&self, text: &str) -> std::collections::BTreeSet<String> {
        self.tokenizer.tokenize(text).into_iter().collect()
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vector = [0.0f32; DIM];
        for token in self.tokens(text) {
            vector[crc32fast::hash(token.as_bytes()) as usize % DIM] += 1.0;
        }
        if vector.iter().all(|value| *value == 0.0) {
            vector[0] = 1.0;
        }
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        vector.iter().map(|value| value / norm).collect()
    }
}

async fn mock_embeddings(
    State(mock): State<Mock>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    mock.counters.embedding_calls.fetch_add(1, Ordering::SeqCst);
    let inputs: Vec<&str> = body["input"]
        .as_array()
        .expect("input array")
        .iter()
        .map(|text| text.as_str().expect("text input"))
        .collect();
    if inputs.iter().any(|text| text.contains(HTTP_500)) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "boom"})),
        );
    }
    if inputs.iter().any(|text| text.contains(SLOW_EMBED)) {
        tokio::time::sleep(SLOW_EMBED_DELAY).await;
    }
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(index, text)| {
            let mut embedding: Vec<f64> = mock.embed(text).into_iter().map(f64::from).collect();
            if text.contains(NON_FINITE) {
                embedding[0] = 1e39;
            }
            json!({"index": index, "embedding": embedding})
        })
        .collect();
    (StatusCode::OK, Json(json!({"data": data})))
}

async fn mock_chat(State(mock): State<Mock>, Json(_body): Json<Value>) -> Json<Value> {
    mock.counters.chat_calls.fetch_add(1, Ordering::SeqCst);
    Json(json!({"choices": [{"message": {"role": "assistant", "content": MOCK_ANSWER}}]}))
}

async fn mock_rerank(State(mock): State<Mock>, Json(body): Json<Value>) -> Json<Value> {
    mock.counters.rerank_calls.fetch_add(1, Ordering::SeqCst);
    let query = mock.tokens(body["query"].as_str().expect("query"));
    let mut results: Vec<(usize, f32)> = body["documents"]
        .as_array()
        .expect("documents")
        .iter()
        .enumerate()
        .map(|(index, document)| {
            let tokens = mock.tokens(document.as_str().expect("document text"));
            let overlap = query.intersection(&tokens).count() as f32;
            (index, overlap / query.len().max(1) as f32)
        })
        .collect();
    results.sort_by(|a, b| b.1.total_cmp(&a.1));
    results.truncate(body["top_n"].as_u64().expect("top_n") as usize);
    let results: Vec<Value> = results
        .into_iter()
        .map(|(index, score)| json!({"index": index, "relevance_score": score}))
        .collect();
    Json(json!({"results": results}))
}

async fn spawn_mock() -> (String, Arc<Counters>) {
    let mock = Mock {
        counters: Arc::new(Counters::default()),
        tokenizer: CjkSparseEmbedder::new(SparseConfig::CjkNgram),
    };
    let counters = Arc::clone(&mock.counters);
    let app = Router::new()
        .route("/v1/embeddings", post(mock_embeddings))
        .route("/v1/chat/completions", post(mock_chat))
        .route("/v1/rerank", post(mock_rerank))
        .with_state(mock);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock");
    let addr = listener.local_addr().expect("mock addr");
    tokio::spawn(async move { axum::serve(listener, app).await.expect("mock server") });
    (format!("http://{addr}/v1"), counters)
}

fn config(collection: &str, provider_base: &str, dim: usize, extra: &[(&str, &str)]) -> AppConfig {
    let dim = dim.to_string();
    let mut vars: HashMap<String, String> = [
        ("QDRANT_URL", qdrant_url().as_str()),
        ("QDRANT_COLLECTION", collection),
        ("LLM_BASE_URL", provider_base),
        ("LLM_API_KEY", "test-key"),
        ("LLM_MODEL", "mock-llm"),
        ("EMBEDDING_BASE_URL", provider_base),
        ("EMBEDDING_API_KEY", "test-key"),
        ("EMBEDDING_MODEL", "mock-embedding"),
        ("EMBEDDING_DIM", dim.as_str()),
        ("RERANKER_PROVIDER", "custom_api"),
        ("RERANKER_BASE_URL", provider_base),
        ("RERANKER_MODEL", "mock-rerank"),
        ("SPARSE_PROVIDER", "cjk_ngram"),
        ("HTTP_MAX_RETRIES", "0"),
        ("QUERY_EMBED_CACHE_CAPACITY", "0"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value.to_owned()))
    .collect();
    for (key, value) in extra {
        vars.insert((*key).to_owned(), (*value).to_owned());
    }
    AppConfig::from_map(&vars).expect("valid test config")
}

// ------------------------------------------------------------------ HTTP harness

struct Harness {
    base: String,
    addr: SocketAddr,
    http: reqwest::Client,
    counters: Arc<Counters>,
    engine: Arc<RagEngine>,
}

impl Harness {
    async fn start(collection: &str, extra: &[(&str, &str)]) -> Self {
        let (provider_base, counters) = spawn_mock().await;
        let engine = RagEngine::new(config(collection, &provider_base, DIM, extra))
            .await
            .expect("engine starts against real Qdrant");
        let engine = Arc::new(engine);
        let app = api::router(Arc::clone(&engine));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind api");
        let addr = listener.local_addr().expect("api addr");
        tokio::spawn(async move { axum::serve(listener, app).await.expect("api server") });
        Self {
            base: format!("http://{addr}"),
            addr,
            http: reqwest::Client::new(),
            counters,
            engine,
        }
    }

    fn embeddings(&self) -> usize {
        self.counters.embedding_calls.load(Ordering::SeqCst)
    }

    fn chats(&self) -> usize {
        self.counters.chat_calls.load(Ordering::SeqCst)
    }

    async fn send(&self, request: reqwest::RequestBuilder) -> (StatusCode, Value) {
        let response = request.send().await.expect("request reaches the API");
        let status = response.status();
        let body = response.json::<Value>().await.expect("JSON response body");
        (status, body)
    }

    async fn ok<T: DeserializeOwned>(&self, request: reqwest::RequestBuilder) -> T {
        let (status, body) = self.send(request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        serde_json::from_value(body).expect("typed response")
    }

    async fn error(&self, request: reqwest::RequestBuilder, expected: StatusCode) -> ErrorBody {
        let (status, body) = self.send(request).await;
        assert_eq!(status, expected, "{body}");
        serde_json::from_value(body).expect("error envelope")
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn post(&self, path: &str, body: Value) -> reqwest::RequestBuilder {
        self.http.post(self.url(path)).json(&body)
    }

    fn upload_request(
        &self,
        kb_id: &str,
        filename: &str,
        bytes: Vec<u8>,
        acl_groups: &str,
        replace_existing: Option<&str>,
    ) -> reqwest::RequestBuilder {
        let mut form = Form::new()
            .percent_encode_noop()
            .part("file", Part::bytes(bytes).file_name(filename.to_owned()))
            .text("acl_groups", acl_groups.to_owned())
            .text("template_type", "policy")
            .text("effective_date", "2026-01-01");
        if let Some(replace) = replace_existing {
            form = form.text("replace_existing", replace.to_owned());
        }
        self.http
            .post(self.url(&format!("/api/v1/kbs/{kb_id}/documents")))
            .multipart(form)
    }

    async fn upload(
        &self,
        kb_id: &str,
        filename: &str,
        bytes: Vec<u8>,
        acl_groups: &str,
        replace_existing: Option<&str>,
    ) -> UploadDocumentResponse {
        self.ok(self.upload_request(kb_id, filename, bytes, acl_groups, replace_existing))
            .await
    }

    async fn retrieve(
        &self,
        query: &str,
        groups: Value,
        kb_ids: Option<Value>,
    ) -> RetrievalResponse {
        let mut body = json!({"query": query, "user_groups": groups});
        if let Some(kb_ids) = kb_ids {
            body["kb_ids"] = kb_ids;
        }
        self.ok(self.post("/api/v1/retrieval/test", body)).await
    }

    async fn chat(&self, query: &str, groups: Value, kb_ids: Option<Value>) -> ChatResponse {
        let mut body = json!({"query": query, "user_groups": groups});
        if let Some(kb_ids) = kb_ids {
            body["kb_ids"] = kb_ids;
        }
        self.ok(self.post("/api/v1/chat", body)).await
    }

    async fn list(&self, kb_id: &str, query: &str) -> ListChunksResponse {
        self.ok(self
            .http
            .get(self.url(&format!("/api/v1/kbs/{kb_id}/chunks{query}"))))
            .await
    }

    async fn patch(&self, chunk_id: Uuid, body: Value) -> PatchChunkResponse {
        self.ok(self
            .http
            .patch(self.url(&format!("/api/v1/chunks/{chunk_id}")))
            .json(&body))
            .await
    }

    async fn delete(&self, doc_id: &str) -> DeleteDocumentResponse {
        self.ok(self
            .http
            .delete(self.url(&format!("/api/v1/documents/{doc_id}"))))
            .await
    }

    async fn all_chunks(&self, kb_id: &str) -> Vec<ChunkRecord> {
        let page = self.list(kb_id, "?limit=200").await;
        assert!(!page.has_more);
        page.items
    }

    /// Asserts the unauthorized/empty-access invariant: zero hits and the LLM untouched.
    async fn assert_no_access(&self, groups: Value, kb_ids: Option<Value>) {
        let chats = self.chats();
        let retrieval = self
            .retrieve(FINANCE_QUERY, groups.clone(), kb_ids.clone())
            .await;
        assert_eq!(retrieval.total_hits, 0, "{retrieval:?}");
        assert!(retrieval.chunks.is_empty());
        let chat = self.chat(FINANCE_QUERY, groups, kb_ids).await;
        assert!(!chat.llm_called);
        assert_eq!(chat.answer, NO_EVIDENCE_ANSWER);
        assert!(chat.citations.is_empty());
        assert_eq!(chat.retrieved_count, 0);
        assert_eq!(self.chats(), chats, "LLM must not be called");
    }
}

// ------------------------------------------------------------------ fixtures

fn utf16_hex(c: char) -> String {
    let mut buf = [0u16; 2];
    c.encode_utf16(&mut buf)
        .iter()
        .map(|unit| format!("{unit:04X}"))
        .collect()
}

/// Two-page digital PDF: Helvetica headings and text, a Type0 CJK line decoded
/// through its ToUnicode CMap, and a ruled table.
fn build_pdf(cjk: &str) -> Vec<u8> {
    let chars: Vec<char> = cjk.chars().collect();
    let cjk_hex: String = (1..=chars.len()).map(|cid| format!("{cid:04X}")).collect();
    let bfchar: String = chars
        .iter()
        .enumerate()
        .map(|(i, c)| format!("<{:04X}> <{}>\n", i + 1, utf16_hex(*c)))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n{} beginbfchar\n{}endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n",
        chars.len(),
        bfchar
    );
    let mut table = String::new();
    for (i, (a, b)) in [("Item", "Qty"), ("SKU-A", "10"), ("SKU-B", "20")]
        .iter()
        .enumerate()
    {
        let baseline = 600.0 - (i as f32) * 24.0 - 17.0;
        table.push_str(&format!(
            "BT /F1 11 Tf 78 {baseline} Td ({a}) Tj ET BT /F1 11 Tf 198 {baseline} Td ({b}) Tj ET\n"
        ));
    }
    let page1 = format!(
        "BT /F1 20 Tf 72 780 Td (Warranty Policy) Tj ET\nBT /F1 11 Tf 72 740 Td (RMA-2026 replacement within 30 days.) Tj ET\nBT /F2 12 Tf 72 700 Td <{cjk_hex}> Tj ET\n0.5 w\n72 528 240 72 re S\n72 576 m 312 576 l S\n72 552 m 312 552 l S\n192 528 m 192 600 l S\n{table}"
    );
    let page2 = "BT /F1 20 Tf 72 780 Td (Return Process) Tj ET\nBT /F1 11 Tf 72 740 Td (Ship the unit back with the RMA number.) Tj ET\n".to_owned();
    let fonts = "/Font << /F1 5 0 R /F2 6 0 R >>";
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_owned(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {fonts} >> /Contents 10 0 R >>"),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {fonts} >> /Contents 11 0 R >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_owned(),
        "<< /Type /Font /Subtype /Type0 /BaseFont /MingLiU /Encoding /Identity-H /DescendantFonts [7 0 R] /ToUnicode 9 0 R >>".to_owned(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MingLiU /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 8 0 R /DW 1000 /CIDToGIDMap /Identity >>".to_owned(),
        "<< /Type /FontDescriptor /FontName /MingLiU /Flags 4 /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>".to_owned(),
        format!("<< /Length {} >>\nstream\n{}endstream", cmap.len(), cmap),
        format!("<< /Length {} >>\nstream\n{}endstream", page1.len(), page1),
        format!("<< /Length {} >>\nstream\n{}endstream", page2.len(), page2),
    ];
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref_at = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

// ------------------------------------------------------------------ tests

#[tokio::test]
async fn startup_fails_fast_on_dimension_mismatch_or_missing_sparse_vector() {
    with_collections(2, |names| async move {
        let (created, dense_only) = (&names[0], &names[1]);
        let unused = "http://127.0.0.1:9/v1";

        let engine = RagEngine::new(config(created, unused, 16, &[]))
            .await
            .expect("creates a fresh collection");
        let info = qdrant()
            .collection_info(created)
            .await
            .expect("collection info")
            .result
            .expect("info result");
        let expected = [
            ("kb_id", PayloadSchemaType::Keyword),
            ("acl_groups", PayloadSchemaType::Keyword),
            ("enabled", PayloadSchemaType::Bool),
            ("doc_id", PayloadSchemaType::Keyword),
            ("filename", PayloadSchemaType::Keyword),
            ("chunk_index", PayloadSchemaType::Integer),
        ];
        for (field, schema) in expected {
            let index = info
                .payload_schema
                .get(field)
                .unwrap_or_else(|| panic!("payload index {field} missing"));
            assert_eq!(index.data_type, schema as i32, "{field}");
        }
        let tenant = info.payload_schema["kb_id"]
            .params
            .as_ref()
            .and_then(|params| params.index_params.as_ref());
        assert!(
            matches!(tenant, Some(IndexParams::KeywordIndexParams(params)) if params.is_tenant == Some(true)),
            "kb_id must be a tenant index: {tenant:?}"
        );

        RagEngine::new(config(created, unused, 16, &[]))
            .await
            .expect("an existing matching collection is accepted (idempotent)");

        match RagEngine::new(config(created, unused, DIM, &[])).await {
            Err(AppError::Config(message)) => {
                assert!(message.contains("16") && message.contains("32"), "{message}");
            }
            Err(other) => panic!("expected a config error, got {other}"),
            Ok(_) => panic!("dimension mismatch must abort startup"),
        }

        let mut vectors = VectorsConfigBuilder::default();
        vectors.add_named_vector_params(
            "text-dense",
            VectorParamsBuilder::new(DIM as u64, Distance::Cosine),
        );
        qdrant()
            .create_collection(CreateCollectionBuilder::new(dense_only).vectors_config(vectors))
            .await
            .expect("create dense-only collection");
        match RagEngine::new(config(dense_only, unused, DIM, &[])).await {
            Err(AppError::Config(message)) => assert!(message.contains("text-sparse"), "{message}"),
            Err(other) => panic!("expected a config error, got {other}"),
            Ok(_) => panic!("a collection without text-sparse must abort startup"),
        }

        qdrant()
            .delete_collection(created)
            .await
            .expect("drop collection under a live engine");
        let health = engine.health().await;
        assert_eq!(health.status, HealthStatus::Error);
        assert!(!health.qdrant.dim_ok);
        let app = api::router(Arc::new(engine));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let response = reqwest::get(format!("http://{addr}/api/v1/health"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    })
    .await;
}

#[tokio::test]
async fn acl_kb_isolation_patch_replace_citations_and_delete_end_to_end() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[]).await;

        let health: HealthResponse = h.ok(h.http.get(h.url("/api/v1/health"))).await;
        assert_eq!(health.status, HealthStatus::Ok, "{health:?}");
        assert_eq!(health.service, "yuuzu-rag");
        assert_eq!(health.resolved_device, "cpu");
        assert!(health.qdrant.connected && health.qdrant.dim_ok);
        assert_eq!(health.qdrant.actual_dim, Some(DIM));

        // two documents, two knowledge bases, two ACL groups
        let finance = h
            .upload(
                "kb-finance",
                FINANCE_PDF,
                build_pdf("退換貨須於三十日內申請並附發票"),
                r#"["finance"]"#,
                None,
            )
            .await;
        assert_eq!(finance.filename, FINANCE_PDF);
        assert_eq!(finance.parser, "native");
        assert_eq!(finance.chunk_count, 2, "{finance:?}");
        assert_eq!(finance.replaced_chunk_count, 0);
        let hr = h
            .upload(
                "kb-hr",
                HR_MD,
                HR_V1.as_bytes().to_vec(),
                "hr, managers",
                None,
            )
            .await;
        assert_eq!(hr.filename, HR_MD);
        assert_eq!(hr.chunk_count, 3, "{hr:?}");

        let finance_chunks = h.all_chunks("kb-finance").await;
        assert_eq!(finance_chunks.len(), 2);
        assert!(finance_chunks.iter().all(|c| {
            c.metadata.acl_groups == vec!["finance"]
                && c.metadata.filename == FINANCE_PDF
                && c.metadata.page_no.is_some()
                && !c.metadata.bboxes.is_empty()
                && c.metadata.template_type == "policy"
                && c.metadata.effective_date.as_deref() == Some("2026-01-01")
        }));
        assert!(
            finance_chunks[0]
                .content
                .starts_with("[章節: Warranty Policy]\n")
        );
        assert!(finance_chunks[0].content.contains("| Item | Qty |"));
        let hr_chunks = h.all_chunks("kb-hr").await;
        assert!(
            hr_chunks
                .iter()
                .all(|c| c.metadata.acl_groups == vec!["hr", "managers"])
        );

        // unauthorized groups, empty groups and an explicitly empty kb list never reach the LLM
        let embeddings_before = h.embeddings();
        h.assert_no_access(json!([]), None).await;
        h.assert_no_access(json!(["   "]), None).await;
        h.assert_no_access(json!(["finance"]), Some(json!([])))
            .await;
        assert_eq!(
            h.embeddings(),
            embeddings_before,
            "empty access must short-circuit before embedding"
        );
        h.assert_no_access(json!(["marketing"]), None).await;
        h.assert_no_access(json!(["hr"]), Some(json!(["kb-finance"])))
            .await;
        assert_eq!(h.chats(), 0);

        // an explicit kb lock only returns that kb; no hit above the threshold suggests expanding
        let locked = h
            .retrieve(
                "特休假 天數",
                json!(["finance", "hr"]),
                Some(json!(["kb-hr"])),
            )
            .await;
        assert!(locked.total_hits > 0, "{locked:?}");
        assert!(locked.chunks.iter().all(|c| c.metadata.kb_id == "kb-hr"));
        assert!(!locked.suggest_expand_kb);
        let miss = h
            .retrieve(
                FINANCE_QUERY,
                json!(["finance", "hr"]),
                Some(json!(["kb-hr"])),
            )
            .await;
        assert_eq!(miss.total_hits, 0, "{miss:?}");
        assert!(miss.suggest_expand_kb);
        let miss_chat = h
            .chat(
                FINANCE_QUERY,
                json!(["finance", "hr"]),
                Some(json!(["kb-hr"])),
            )
            .await;
        assert!(!miss_chat.llm_called && miss_chat.suggest_expand_kb);
        assert_eq!(h.chats(), 0);
        let open = h
            .retrieve(FINANCE_QUERY, json!(["finance", "hr"]), None)
            .await;
        assert!(open.total_hits > 0);
        assert!(open.chunks.iter().all(|c| c.metadata.kb_id == "kb-finance"));
        assert!(!open.suggest_expand_kb);

        // authorized chat returns citations that map back to stored chunks
        let chat = h.chat(FINANCE_QUERY, json!(["finance"]), None).await;
        assert!(chat.llm_called);
        assert_eq!(h.chats(), 1);
        assert_eq!(chat.answer, MOCK_ANSWER);
        assert!(chat.retrieved_count >= 1);
        assert_eq!(chat.citations.len(), 1, "[99] must be ignored: {chat:?}");
        for citation in &chat.citations {
            assert!(citation.index as usize <= chat.retrieved_count);
            let stored = finance_chunks
                .iter()
                .find(|c| c.metadata.chunk_id == citation.chunk_id)
                .expect("cited chunk exists in Qdrant");
            assert_eq!(citation.kb_id, stored.metadata.kb_id);
            assert_eq!(citation.doc_id, stored.metadata.doc_id);
            assert_eq!(citation.filename, stored.metadata.filename);
            assert_eq!(citation.page_no, stored.metadata.page_no);
            assert_eq!(citation.bboxes, stored.metadata.bboxes);
            assert_eq!(citation.page_no, Some(1));
            assert!(!citation.bboxes.is_empty());
        }

        // disabling is metadata-only and takes effect on the very next retrieval
        let target = h
            .retrieve(FINANCE_QUERY, json!(["finance"]), None)
            .await
            .chunks[0]
            .metadata
            .chunk_id;
        let embeddings = h.embeddings();
        let disabled = h.patch(target, json!({"enabled": false})).await;
        assert!(!disabled.reembedded);
        assert!(!disabled.chunk.metadata.enabled);
        assert_eq!(h.embeddings(), embeddings, "metadata patch must not embed");
        let after = h.retrieve(FINANCE_QUERY, json!(["finance"]), None).await;
        assert!(
            after.chunks.iter().all(|c| c.metadata.chunk_id != target),
            "{after:?}"
        );

        let embeddings = h.embeddings();
        let regrouped = h
            .patch(target, json!({"enabled": true, "acl_groups": ["auditors"]}))
            .await;
        assert!(!regrouped.reembedded);
        assert_eq!(h.embeddings(), embeddings, "metadata patch must not embed");
        let finance_view = h.retrieve(FINANCE_QUERY, json!(["finance"]), None).await;
        assert!(
            finance_view
                .chunks
                .iter()
                .all(|c| c.metadata.chunk_id != target)
        );
        let auditor_view = h.retrieve(FINANCE_QUERY, json!(["auditors"]), None).await;
        assert_eq!(auditor_view.chunks[0].metadata.chunk_id, target);

        // editing content re-embeds and the new keyword is retrievable immediately
        let sick_leave = hr_chunks
            .iter()
            .find(|c| c.content.contains("病假"))
            .expect("sick leave chunk");
        let embeddings = h.embeddings();
        let edited = h
            .patch(
                sick_leave.metadata.chunk_id,
                json!({"content": "ZEBRA-7781 彩虹獨角獸補休規定"}),
            )
            .await;
        assert!(edited.reembedded);
        assert_eq!(h.embeddings(), embeddings + 1);
        let mut expected_meta = sick_leave.metadata.clone();
        expected_meta.enabled = true;
        assert_eq!(edited.chunk.metadata, expected_meta);
        let found = h
            .retrieve("ZEBRA-7781 彩虹獨角獸", json!(["hr"]), None)
            .await;
        assert_eq!(
            found.chunks[0].metadata.chunk_id,
            sick_leave.metadata.chunk_id
        );
        assert_eq!(found.chunks[0].content, "ZEBRA-7781 彩虹獨角獸補休規定");

        // PATCH validation
        let chunk_url = h.url(&format!("/api/v1/chunks/{}", sick_leave.metadata.chunk_id));
        for body in [
            json!({}),
            json!({"acl_groups": []}),
            json!({"content": "   "}),
        ] {
            let error = h
                .error(
                    h.http.patch(&chunk_url).json(&body),
                    StatusCode::BAD_REQUEST,
                )
                .await;
            assert_eq!(error.error.code, "BAD_REQUEST");
        }
        let missing = h
            .error(
                h.http
                    .patch(h.url(&format!("/api/v1/chunks/{}", Uuid::new_v4())))
                    .json(&json!({"enabled": false})),
                StatusCode::NOT_FOUND,
            )
            .await;
        assert_eq!(missing.error.code, "NOT_FOUND");
        h.error(
            h.http
                .patch(h.url("/api/v1/chunks/not-a-uuid"))
                .json(&json!({"enabled": false})),
            StatusCode::BAD_REQUEST,
        )
        .await;

        // write-then-reconcile: identical re-upload converges, a shorter v2 clears stale chunks
        let same = h
            .upload(
                "kb-hr",
                HR_MD,
                HR_V1.as_bytes().to_vec(),
                r#"["hr"]"#,
                Some("true"),
            )
            .await;
        assert_eq!(same.doc_id, hr.doc_id);
        assert_eq!(same.chunk_count, 3);
        assert_eq!(same.replaced_chunk_count, 0);
        let restored = h.all_chunks("kb-hr").await;
        assert_eq!(restored.len(), 3);
        assert!(restored.iter().all(|c| c.metadata.acl_groups == vec!["hr"]));
        assert!(restored.iter().any(|c| c.content.contains("病假")));

        let v2 = h
            .upload(
                "kb-hr",
                HR_MD,
                HR_V2.as_bytes().to_vec(),
                r#"["hr"]"#,
                Some("true"),
            )
            .await;
        assert_ne!(v2.doc_id, hr.doc_id);
        assert_eq!(v2.chunk_count, 1);
        assert_eq!(v2.replaced_chunk_count, 3);
        let converged = h.all_chunks("kb-hr").await;
        assert_eq!(converged.len(), 1);
        assert_eq!(converged[0].metadata.doc_id, v2.doc_id);

        let copy = h
            .upload(
                "kb-hr",
                HR_MD,
                HR_V2.as_bytes().to_vec(),
                r#"["hr"]"#,
                Some("false"),
            )
            .await;
        assert_ne!(copy.doc_id, v2.doc_id);
        assert_eq!(h.all_chunks("kb-hr").await.len(), 2);
        let reconciled = h
            .upload("kb-hr", HR_MD, HR_V2.as_bytes().to_vec(), r#"["hr"]"#, None)
            .await;
        assert_eq!(reconciled.doc_id, v2.doc_id);
        assert_eq!(reconciled.replaced_chunk_count, 1);
        assert_eq!(h.all_chunks("kb-hr").await.len(), 1);

        // list pagination is ordered by (doc_id, chunk_index) and bounded
        let first = h.list("kb-finance", "?limit=1").await;
        assert_eq!(first.items.len(), 1);
        assert!(first.has_more);
        assert_eq!(first.items[0].metadata.chunk_index, 0);
        let second = h.list("kb-finance", "?limit=1&offset=1").await;
        assert_eq!(second.items[0].metadata.chunk_index, 1);
        assert!(!second.has_more);
        let by_doc = h
            .list("kb-finance", &format!("?doc_id={}", finance.doc_id))
            .await;
        assert_eq!(by_doc.items.len(), 2);
        for query in ["?limit=0", "?limit=201", "?offset=10001", "?limit=abc"] {
            h.error(
                h.http
                    .get(h.url(&format!("/api/v1/kbs/kb-finance/chunks{query}"))),
                StatusCode::BAD_REQUEST,
            )
            .await;
        }

        // delete is complete and idempotent
        let deleted = h.delete(&v2.doc_id).await;
        assert_eq!(deleted.deleted_chunks, 1);
        assert_eq!(h.delete(&v2.doc_id).await.deleted_chunks, 0);
        assert!(h.all_chunks("kb-hr").await.is_empty());
        assert_eq!(h.delete(&finance.doc_id).await.deleted_chunks, 2);
        assert!(h.all_chunks("kb-finance").await.is_empty());

        let unknown = h
            .error(h.http.get(h.url("/api/v1/nope")), StatusCode::NOT_FOUND)
            .await;
        assert_eq!(unknown.error.code, "NOT_FOUND");
    })
    .await;
}

#[tokio::test]
async fn rate_limit_upload_limit_and_request_validation() {
    with_collections(1, |names| async move {
        let limited = Harness::start(
            &names[0],
            &[("RATE_LIMIT_RPS", "1"), ("RATE_LIMIT_BURST", "1")],
        )
        .await;
        let body = json!({"query": "anything", "user_groups": []});
        limited
            .ok::<RetrievalResponse>(limited.post("/api/v1/retrieval/test", body.clone()))
            .await;
        let response = limited
            .post("/api/v1/retrieval/test", body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        let retry_after: u64 = response.headers()["retry-after"]
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(retry_after >= 1);
        let envelope: ErrorBody = response.json().await.unwrap();
        assert_eq!(envelope.error.code, "TOO_MANY_REQUESTS");
        for _ in 0..3 {
            let health = limited
                .http
                .get(limited.url("/api/v1/health"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                health.status(),
                StatusCode::OK,
                "health is exempt from rate limits"
            );
        }

        let h = Harness::start(&names[0], &[("MAX_UPLOAD_BYTES", "1024")]).await;
        let small_overflow = h
            .error(
                h.upload_request("kb", "大檔.md", vec![b'a'; 4096], r#"["g"]"#, None),
                StatusCode::PAYLOAD_TOO_LARGE,
            )
            .await;
        assert_eq!(small_overflow.error.code, "PAYLOAD_TOO_LARGE");
        h.error(
            h.upload_request("kb", "超大檔.md", vec![b'a'; 200 * 1024], r#"["g"]"#, None),
            StatusCode::PAYLOAD_TOO_LARGE,
        )
        .await;
        for groups in ["[]", " , ", "[\"a\", 1]"] {
            h.error(
                h.upload_request("kb", "x.md", b"# t\n\nbody".to_vec(), groups, None),
                StatusCode::BAD_REQUEST,
            )
            .await;
        }
        h.error(
            h.upload_request("kb", "x.exe", b"MZ".to_vec(), r#"["g"]"#, None),
            StatusCode::BAD_REQUEST,
        )
        .await;
        h.error(
            h.post(
                "/api/v1/retrieval/test",
                json!({"query": " ", "user_groups": ["g"]}),
            ),
            StatusCode::BAD_REQUEST,
        )
        .await;
        h.error(
            h.post(
                "/api/v1/retrieval/test",
                json!({"query": "q", "user_groups": ["g"], "top_k": 51}),
            ),
            StatusCode::BAD_REQUEST,
        )
        .await;
        h.error(
            h.http
                .post(h.url("/api/v1/chat"))
                .header("content-type", "application/json")
                .body("{not json"),
            StatusCode::BAD_REQUEST,
        )
        .await;
    })
    .await;
}

// ------------------------------------------------------------------ regression: /interrogate findings

fn patch_request(h: &Harness, chunk_id: Uuid, body: Value) -> reqwest::RequestBuilder {
    h.http
        .patch(h.url(&format!("/api/v1/chunks/{chunk_id}")))
        .json(&body)
}

/// Lets the slow content PATCH take the filename lock before the racing writer starts.
async fn after_head_start<T>(future: impl Future<Output = T>) -> T {
    tokio::time::sleep(Duration::from_millis(300)).await;
    future.await
}

async fn chunk_by_id(h: &Harness, kb_id: &str, chunk_id: Uuid) -> Option<ChunkRecord> {
    h.all_chunks(kb_id)
        .await
        .into_iter()
        .find(|chunk| chunk.metadata.chunk_id == chunk_id)
}

#[tokio::test]
async fn concurrent_chunk_writers_serialize_per_filename() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[]).await;
        let seed = |kb: &'static str| {
            let h = &h;
            async move {
                let doc = h
                    .upload(kb, HR_MD, HR_V1.as_bytes().to_vec(), r#"["hr"]"#, None)
                    .await;
                let chunks = h.all_chunks(kb).await;
                assert_eq!(chunks.len(), 3);
                (doc, chunks[0].metadata.chunk_id)
            }
        };

        // (a) a slow content edit must not overwrite a concurrent disable
        let (_, target) = seed("kb-race-a").await;
        let content = format!("{SLOW_EMBED} 補休規定 RACE-A");
        let (edited, disabled) = tokio::join!(
            h.patch(target, json!({"content": content})),
            after_head_start(h.patch(target, json!({"enabled": false}))),
        );
        assert!(edited.reembedded);
        assert_eq!(
            disabled.chunk.content, content,
            "metadata PATCH ran after the edit"
        );
        let stored = chunk_by_id(&h, "kb-race-a", target)
            .await
            .expect("chunk kept");
        assert_eq!(stored.content, content);
        assert!(
            !stored.metadata.enabled,
            "lost update: enabled=false was overwritten"
        );

        // (b) ACL tightening during a slow content edit is never rolled back
        let (_, target) = seed("kb-race-b").await;
        let content = format!("{SLOW_EMBED} ZEBRA-RACE-B 補休");
        let (edited, regrouped) = tokio::join!(
            h.patch(target, json!({"content": content})),
            after_head_start(h.patch(target, json!({"acl_groups": ["auditors"]}))),
        );
        assert!(edited.reembedded);
        assert_eq!(regrouped.chunk.content, content);
        let stored = chunk_by_id(&h, "kb-race-b", target)
            .await
            .expect("chunk kept");
        assert_eq!(stored.metadata.acl_groups, vec!["auditors"]);
        let hr_view = h.retrieve("ZEBRA-RACE-B", json!(["hr"]), None).await;
        assert!(
            hr_view.chunks.iter().all(|c| c.metadata.chunk_id != target),
            "ACL bypass: {hr_view:?}"
        );
        let auditor_view = h.retrieve("ZEBRA-RACE-B", json!(["auditors"]), None).await;
        assert_eq!(auditor_view.chunks[0].metadata.chunk_id, target);

        // (c) a DELETE racing a slow content edit leaves nothing behind
        let (doc, target) = seed("kb-race-c").await;
        let content = format!("{SLOW_EMBED} RACE-C");
        let (edited, deleted) = tokio::join!(
            h.patch(target, json!({"content": content})),
            after_head_start(h.delete(&doc.doc_id)),
        );
        assert!(edited.reembedded);
        assert_eq!(deleted.deleted_chunks, 3);
        assert!(
            h.all_chunks("kb-race-c").await.is_empty(),
            "a deleted chunk was resurrected"
        );

        // (d) replace_existing with a shorter v2 racing a slow content edit of a v1 chunk
        let (_, target) = seed("kb-race-d").await;
        let content = format!("{SLOW_EMBED} RACE-D");
        let (edited, v2) = tokio::join!(
            h.patch(target, json!({"content": content})),
            after_head_start(h.upload(
                "kb-race-d",
                HR_MD,
                HR_V2.as_bytes().to_vec(),
                r#"["hr"]"#,
                Some("true"),
            )),
        );
        assert!(edited.reembedded);
        assert_eq!(v2.replaced_chunk_count, 3);
        let converged = h.all_chunks("kb-race-d").await;
        assert_eq!(converged.len(), v2.chunk_count, "{converged:?}");
        assert!(converged.iter().all(|c| c.metadata.doc_id == v2.doc_id));

        // (e) a PATCH that waited on a replacing upload re-reads and finds its chunk gone
        let (_, target) = seed("kb-race-e").await;
        let slow_v2 = format!("{HR_V2}\n{SLOW_EMBED}\n");
        let (v2, gone) = tokio::join!(
            h.upload(
                "kb-race-e",
                HR_MD,
                slow_v2.into_bytes(),
                r#"["hr"]"#,
                Some("true"),
            ),
            after_head_start(h.error(
                patch_request(&h, target, json!({"enabled": false})),
                StatusCode::NOT_FOUND,
            )),
        );
        assert_eq!(gone.error.code, "NOT_FOUND");
        let converged = h.all_chunks("kb-race-e").await;
        assert_eq!(converged.len(), v2.chunk_count);
        assert!(converged.iter().all(|c| c.metadata.doc_id == v2.doc_id));
    })
    .await;
}

#[tokio::test]
async fn non_finite_embeddings_are_rejected_before_qdrant() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[]).await;
        let body = format!("# 標題\n\n內容 {NON_FINITE}\n");
        let error = h
            .error(
                h.upload_request("kb-nan", "nan.md", body.into_bytes(), r#"["g"]"#, None),
                StatusCode::BAD_GATEWAY,
            )
            .await;
        assert_eq!(error.error.code, "UPSTREAM_INVALID_RESPONSE");
        assert!(
            h.all_chunks("kb-nan").await.is_empty(),
            "nothing may reach Qdrant"
        );
        let query = h
            .error(
                h.post(
                    "/api/v1/retrieval/test",
                    json!({"query": NON_FINITE, "user_groups": ["g"]}),
                ),
                StatusCode::BAD_GATEWAY,
            )
            .await;
        assert_eq!(query.error.code, "UPSTREAM_INVALID_RESPONSE");
    })
    .await;
}

#[tokio::test]
async fn http_500_from_embedding_opens_circuit_and_degrades_health() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2")]).await;
        let probe = json!({"query": HTTP_500, "user_groups": ["g"]});
        for _ in 0..2 {
            let error = h
                .error(
                    h.post("/api/v1/retrieval/test", probe.clone()),
                    StatusCode::BAD_GATEWAY,
                )
                .await;
            assert_eq!(error.error.code, "UPSTREAM_ERROR");
        }
        let health: HealthResponse = h.ok(h.http.get(h.url("/api/v1/health"))).await;
        assert_eq!(health.status, HealthStatus::Degraded, "{health:?}");
        let embedding = health
            .providers
            .iter()
            .find(|p| p.role == "embedding")
            .expect("embedding provider");
        assert_eq!(
            embedding.circuit,
            Some(yuuzu_rag::resilience::BreakerState::Open)
        );
        let open = h
            .error(
                h.post("/api/v1/retrieval/test", probe),
                StatusCode::SERVICE_UNAVAILABLE,
            )
            .await;
        assert_eq!(open.error.code, "CIRCUIT_OPEN");
    })
    .await;
}

#[tokio::test]
async fn full_ingest_gate_rejects_upload_before_reading_the_body() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[("MAX_CONCURRENT_INGEST", "1")]).await;
        let held = h.engine.try_acquire_ingest_permit().expect("free slot");

        let boundary = "gateprobeboundary";
        let head = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"acl_groups\"\r\n\r\ng\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.md\"\r\n\r\n"
        );
        let tail = format!("\r\n--{boundary}--\r\n");
        let declared = head.len() + 40_000_000 + tail.len();
        let mut stream = tokio::net::TcpStream::connect(h.addr).await.expect("connect");
        let request = format!(
            "POST /api/v1/kbs/kb-gate/documents HTTP/1.1\r\nHost: test\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {declared}\r\n\r\n{head}"
        );
        stream.write_all(request.as_bytes()).await.expect("send head");
        stream.write_all(&vec![b'y'; 64 * 1024]).await.expect("send 64 KiB");
        let mut response = Vec::new();
        let mut buffer = [0u8; 1024];
        tokio::time::timeout(Duration::from_secs(5), async {
            while !response.windows(4).any(|w| w == b"\r\n\r\n") {
                let read = stream.read(&mut buffer).await.expect("read response");
                assert!(read > 0, "connection closed without a response");
                response.extend_from_slice(&buffer[..read]);
            }
        })
        .await
        .expect("the gate must answer before the remaining ~40 MB are sent");
        let text = String::from_utf8_lossy(&response).to_ascii_lowercase();
        assert!(text.starts_with("http/1.1 429"), "{text}");
        assert!(text.contains("retry-after: 1"), "{text}");
        drop(stream);

        drop(held);
        let accepted = h
            .upload("kb-gate", "ok.md", b"# T\n\nbody".to_vec(), r#"["g"]"#, None)
            .await;
        assert_eq!(accepted.chunk_count, 1);
    })
    .await;
}

#[tokio::test]
async fn startup_fails_fast_on_distance_or_payload_index_drift() {
    with_collections(3, |names| async move {
        let unused = "http://127.0.0.1:9/v1";
        let client = qdrant();
        let create = |name: String, distance: Distance| {
            let client = qdrant();
            async move {
                let mut vectors = VectorsConfigBuilder::default();
                vectors.add_named_vector_params(
                    "text-dense",
                    VectorParamsBuilder::new(DIM as u64, distance),
                );
                let mut sparse = SparseVectorsConfigBuilder::default();
                sparse.add_named_vector_params("text-sparse", SparseVectorParamsBuilder::default());
                client
                    .create_collection(
                        CreateCollectionBuilder::new(name)
                            .vectors_config(vectors)
                            .sparse_vectors_config(sparse),
                    )
                    .await
                    .expect("create drifted collection");
            }
        };
        let startup_error = |name: String| async move {
            match RagEngine::new(config(&name, unused, DIM, &[])).await {
                Err(AppError::Config(message)) => message,
                Err(other) => panic!("expected a config error, got {other}"),
                Ok(_) => panic!("schema drift in {name} must abort startup"),
            }
        };

        create(names[0].clone(), Distance::Euclid).await;
        let message = startup_error(names[0].clone()).await;
        assert!(
            message.contains("Cosine") && message.contains("Euclid"),
            "{message}"
        );

        create(names[1].clone(), Distance::Cosine).await;
        client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(&names[1], "kb_id", FieldType::Keyword)
                    .wait(true),
            )
            .await
            .expect("plain kb_id index");
        let message = startup_error(names[1].clone()).await;
        assert!(
            message.contains("kb_id") && message.contains("is_tenant"),
            "{message}"
        );

        create(names[2].clone(), Distance::Cosine).await;
        client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    &names[2],
                    "chunk_index",
                    FieldType::Keyword,
                )
                .wait(true),
            )
            .await
            .expect("mistyped chunk_index index");
        let message = startup_error(names[2].clone()).await;
        assert!(
            message.contains("chunk_index") && message.contains("Integer"),
            "{message}"
        );
    })
    .await;
}

#[tokio::test]
async fn embedded_ui_and_kb_document_discovery() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[]).await;

        for (path, content_type, marker) in [
            ("/", "text/html; charset=utf-8", "<html lang=\"zh-Hant\">"),
            (
                "/ui/styles.css",
                "text/css; charset=utf-8",
                "--primary: #2563EB",
            ),
            (
                "/ui/app.js",
                "application/javascript; charset=utf-8",
                "/api/v1/kbs",
            ),
        ] {
            let response = h.http.get(h.url(path)).send().await.expect("ui asset");
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(
                response.headers()[reqwest::header::CONTENT_TYPE],
                content_type,
                "{path}"
            );
            let body = response.text().await.expect("asset body");
            assert!(body.contains(marker), "{path} must contain {marker:?}");
            assert!(
                !body.contains("http://") && !body.contains("https://"),
                "{path} must not reference any external URL (offline UI)"
            );
        }
        for (path, content_type) in [
            (
                "/ui/vendor/pdfjs/pdf.min.mjs",
                "text/javascript; charset=utf-8",
            ),
            (
                "/ui/vendor/pdfjs/pdf.worker.min.mjs",
                "text/javascript; charset=utf-8",
            ),
            ("/ui/vendor/pdfjs/wasm/jbig2.wasm", "application/wasm"),
            (
                "/ui/vendor/pdfjs/cmaps/UniCNS-UTF16-H.bcmap",
                "application/octet-stream",
            ),
        ] {
            let response = h.http.get(h.url(path)).send().await.expect("vendor asset");
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(
                response.headers()[reqwest::header::CONTENT_TYPE],
                content_type,
                "{path}"
            );
            let body = response.bytes().await.expect("vendor body");
            assert!(!body.is_empty(), "{path} must not be empty");
        }
        let (status, body) = h
            .send(h.http.get(h.url("/ui/vendor/pdfjs/missing.mjs")))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        assert_eq!(body["error"]["code"], "NOT_FOUND");
        let (status, body) = h.send(h.http.get(h.url("/api/v1/nope"))).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        assert_eq!(body["error"]["code"], "NOT_FOUND");

        let empty: ListKbsResponse = h.ok(h.http.get(h.url("/api/v1/kbs"))).await;
        assert!(empty.kbs.is_empty(), "{empty:?}");

        let hr = h
            .upload(
                "kb-hr",
                HR_MD,
                HR_V1.as_bytes().to_vec(),
                "hr, managers",
                None,
            )
            .await;
        let notes = h
            .upload(
                "kb-hr",
                "a-notes.md",
                b"# Notes\n\nQuarterly HR notes.".to_vec(),
                r#"["hr"]"#,
                None,
            )
            .await;
        let finance = h
            .upload(
                "kb-finance",
                FINANCE_PDF,
                build_pdf("退換貨須於三十日內申請並附發票"),
                r#"["finance"]"#,
                None,
            )
            .await;

        let kbs: ListKbsResponse = h.ok(h.http.get(h.url("/api/v1/kbs"))).await;
        assert_eq!(
            kbs.kbs,
            vec![
                KbSummary {
                    kb_id: "kb-finance".to_owned(),
                    doc_count: 1,
                    chunk_count: finance.chunk_count as u64,
                },
                KbSummary {
                    kb_id: "kb-hr".to_owned(),
                    doc_count: 2,
                    chunk_count: (hr.chunk_count + notes.chunk_count) as u64,
                },
            ]
        );

        let hr_chunks = h
            .list("kb-hr", &format!("?doc_id={}", hr.doc_id))
            .await
            .items;
        assert_eq!(hr_chunks.len(), hr.chunk_count);
        h.patch(hr_chunks[0].metadata.chunk_id, json!({"enabled": false}))
            .await;
        h.patch(
            hr_chunks[1].metadata.chunk_id,
            json!({"acl_groups": ["auditors", "hr"]}),
        )
        .await;

        let docs: ListDocumentsResponse =
            h.ok(h.http.get(h.url("/api/v1/kbs/kb-hr/documents"))).await;
        assert_eq!(docs.kb_id, "kb-hr");
        assert_eq!(
            docs.documents,
            vec![
                DocumentSummary {
                    doc_id: notes.doc_id.clone(),
                    filename: "a-notes.md".to_owned(),
                    source_hash: notes.source_hash.clone(),
                    chunk_count: notes.chunk_count as u64,
                    enabled_count: notes.chunk_count as u64,
                    acl_groups: vec!["hr".to_owned()],
                    template_type: "policy".to_owned(),
                    effective_date: Some("2026-01-01".to_owned()),
                },
                DocumentSummary {
                    doc_id: hr.doc_id.clone(),
                    filename: HR_MD.to_owned(),
                    source_hash: hr.source_hash.clone(),
                    chunk_count: hr.chunk_count as u64,
                    enabled_count: hr.chunk_count as u64 - 1,
                    acl_groups: vec![
                        "auditors".to_owned(),
                        "hr".to_owned(),
                        "managers".to_owned()
                    ],
                    template_type: "policy".to_owned(),
                    effective_date: Some("2026-01-01".to_owned()),
                },
            ],
            "documents are aggregated per doc_id and sorted by filename"
        );

        let unknown: ListDocumentsResponse = h
            .ok(h.http.get(h.url("/api/v1/kbs/kb-unknown/documents")))
            .await;
        assert_eq!(unknown.kb_id, "kb-unknown");
        assert!(unknown.documents.is_empty());

        h.delete(&notes.doc_id).await;
        let after: ListKbsResponse = h.ok(h.http.get(h.url("/api/v1/kbs"))).await;
        assert_eq!(after.kbs[1].kb_id, "kb-hr");
        assert_eq!(after.kbs[1].doc_count, 1);
        assert_eq!(after.kbs[1].chunk_count, hr.chunk_count as u64);

        // Discovery endpoints are rate limited; the embedded UI is not.
        let limited = Harness::start(
            &names[0],
            &[("RATE_LIMIT_RPS", "1"), ("RATE_LIMIT_BURST", "1")],
        )
        .await;
        limited
            .ok::<ListKbsResponse>(limited.http.get(limited.url("/api/v1/kbs")))
            .await;
        let throttled = limited
            .http
            .get(limited.url("/api/v1/kbs/kb-hr/documents"))
            .send()
            .await
            .unwrap();
        assert_eq!(throttled.status(), StatusCode::TOO_MANY_REQUESTS);
        for path in ["/", "/ui/styles.css", "/ui/app.js", "/", "/ui/app.js"] {
            let response = limited.http.get(limited.url(path)).send().await.unwrap();
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{path} is exempt from rate limits"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn settings_hot_reload_and_original_file_serving() {
    with_collections(1, |names| async move {
        let h = Harness::start(&names[0], &[]).await;

        let pdf_bytes = build_pdf("退換貨須於三十日內申請並附發票");
        let pdf_doc = h
            .upload(
                "kb-finance",
                FINANCE_PDF,
                pdf_bytes.clone(),
                r#"["finance"]"#,
                None,
            )
            .await;
        let md_doc = h
            .upload("kb-hr", HR_MD, HR_V1.as_bytes().to_vec(), r#"["hr"]"#, None)
            .await;

        // Original PDF served inline with nosniff and exact bytes
        let pdf_resp = h
            .http
            .get(h.url(&format!("/api/v1/documents/{}/file", pdf_doc.doc_id)))
            .send()
            .await
            .unwrap();
        assert_eq!(pdf_resp.status(), StatusCode::OK);
        assert_eq!(
            pdf_resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("application/pdf")
        );
        assert_eq!(
            pdf_resp
                .headers()
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff")
        );
        assert!(
            pdf_resp
                .headers()
                .get("content-disposition")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .starts_with("inline;")
        );
        assert_eq!(
            pdf_resp.bytes().await.unwrap().as_ref(),
            pdf_bytes.as_slice()
        );

        // Markdown served strictly as text/plain (never text/html) and supports ?download=1
        let md_resp = h
            .http
            .get(h.url(&format!(
                "/api/v1/documents/{}/file?download=1",
                md_doc.doc_id
            )))
            .send()
            .await
            .unwrap();
        assert_eq!(md_resp.status(), StatusCode::OK);
        assert_eq!(
            md_resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("text/plain; charset=utf-8")
        );
        assert!(
            md_resp
                .headers()
                .get("content-disposition")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .starts_with("attachment;")
        );
        assert_eq!(md_resp.bytes().await.unwrap().as_ref(), HR_V1.as_bytes());

        // Deleting a document also removes access to its original file
        h.delete(&pdf_doc.doc_id).await;
        let gone = h
            .http
            .get(h.url(&format!("/api/v1/documents/{}/file", pdf_doc.doc_id)))
            .send()
            .await
            .unwrap();
        assert_eq!(gone.status(), StatusCode::NOT_FOUND);

        // GET /api/v1/settings redacts API keys and exposes current models
        let raw_settings = h
            .http
            .get(h.url("/api/v1/settings"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            !raw_settings.contains("test-key"),
            "raw secrets must never appear in settings payload"
        );
        let settings: SettingsResponse = serde_json::from_str(&raw_settings).unwrap();
        assert!(settings.llm.api_key_set);
        assert_eq!(settings.sparse_provider, "cjk_ngram");

        // PUT /api/v1/settings hot-reloads allowed model/sparse/threshold updates
        let updated: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "sparse_provider": "cjk_jieba",
                "llm": { "model": "gpt-4.1-mini", "temperature": 0.25 },
                "reranker": { "score_threshold": 0.42 }
            })))
            .await;
        assert_eq!(updated.settings.llm.model, "gpt-4.1-mini");
        assert_eq!(updated.settings.sparse_provider, "cjk_jieba");
        assert!((updated.settings.reranker.score_threshold - 0.42).abs() < 1e-4);
        assert!(updated.reloaded.contains(&"llm".to_owned()));
        assert!(updated.reloaded.contains(&"sparse".to_owned()));
        assert!(updated.reloaded.contains(&"reranker".to_owned()));

        // Policy-excluded models and RapidOCR are rejected with 400 and leave active settings intact
        let bad_model = h
            .http
            .put(h.url("/api/v1/settings"))
            .json(&json!({ "llm": { "model": "qwen2.5-72b" } }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_model.status(), StatusCode::BAD_REQUEST);

        let bad_ocr = h
            .http
            .put(h.url("/api/v1/settings"))
            .json(&json!({
                "parser": {
                    "provider": "docling_serve",
                    "docling_url": "http://127.0.0.1:5001",
                    "ocr_engine": "rapidocr"
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_ocr.status(), StatusCode::BAD_REQUEST);

        // Hot-reload new compliant OCR engines (nemotron_parse, tesseract_best, vlm_api)
        let nemotron: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "parser": {
                    "provider": "docling_serve",
                    "docling_url": "http://127.0.0.1:5001",
                    "ocr_engine": "nemotron_parse",
                    "images_scale": 2.0
                }
            })))
            .await;
        assert_eq!(nemotron.settings.parser.ocr_engine, "nemotron_parse");
        assert!(nemotron.reloaded.contains(&"parser".to_owned()));
        assert!(
            nemotron
                .settings
                .presets
                .ocr_engines
                .iter()
                .any(|e| e == "nemotron_parse")
        );
        assert!(
            nemotron
                .settings
                .presets
                .ocr_engines
                .iter()
                .any(|e| e == "tesseract_best")
        );

        let vlm_ok: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "parser": {
                    "provider": "docling_serve",
                    "docling_url": "http://127.0.0.1:5001",
                    "ocr_engine": "vlm_api",
                    "vlm_api_url": "http://127.0.0.1:11434/v1",
                    "vlm_api_key": "vlm-secret-token",
                    "vlm_api_model": "gemma3:12b"
                }
            })))
            .await;
        assert_eq!(vlm_ok.settings.parser.ocr_engine, "vlm_api");
        assert_eq!(
            vlm_ok.settings.parser.vlm_api_model.as_deref(),
            Some("gemma3:12b")
        );
        assert!(vlm_ok.settings.parser.vlm_api_key_set);
        let raw_vlm = serde_json::to_string(&vlm_ok.settings).unwrap();
        assert!(!raw_vlm.contains("vlm-secret-token"));

        for banned_vlm in [
            "datalab-to/chandra-ocr-2",
            "lightonai/LightOnOCR-2-1B",
            "got_ocr_2",
        ] {
            let rej = h
                .http
                .put(h.url("/api/v1/settings"))
                .json(&json!({
                    "parser": {
                        "provider": "docling_serve",
                        "docling_url": "http://127.0.0.1:5001",
                        "ocr_engine": "vlm_api",
                        "vlm_api_url": "http://127.0.0.1:11434/v1",
                        "vlm_api_model": banned_vlm
                    }
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                rej.status(),
                StatusCode::BAD_REQUEST,
                "{banned_vlm} must be rejected"
            );
        }

        let after: SettingsResponse = h.ok(h.http.get(h.url("/api/v1/settings"))).await;
        assert_eq!(after.llm.model, "gpt-4.1-mini");
        assert_eq!(after.sparse_provider, "cjk_jieba");
        assert_eq!(after.parser.ocr_engine, "vlm_api");

        // custom_provider allows custom model names & masks extra_headers in GET/PUT responses
        let custom_resp: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "llm": {
                    "provider": "custom_provider",
                    "model": "Qwen/Qwen2.5-72B",
                    "extra_headers": { "X-Custom-Llm": "llm-hdr-secret" }
                },
                "parser": {
                    "provider": "docling_serve",
                    "docling_url": "http://127.0.0.1:5001",
                    "ocr_engine": "vlm_api",
                    "vlm_api_url": "http://127.0.0.1:11434/v1",
                    "vlm_api_model": "qwen2.5-vl-72b",
                    "vlm_custom_provider": true,
                    "vlm_extra_headers": { "X-Custom-Vlm": "vlm-hdr-secret" }
                }
            })))
            .await;
        assert_eq!(custom_resp.settings.llm.provider, "custom_provider");
        assert_eq!(custom_resp.settings.llm.model, "Qwen/Qwen2.5-72B");
        assert_eq!(
            custom_resp.settings.llm.extra_header_names,
            vec!["x-custom-llm".to_owned()]
        );
        assert!(custom_resp.settings.parser.vlm_custom_provider);
        assert_eq!(
            custom_resp.settings.parser.vlm_extra_header_names,
            vec!["x-custom-vlm".to_owned()]
        );
        let raw_custom = serde_json::to_string(&custom_resp.settings).unwrap();
        assert!(!raw_custom.contains("llm-hdr-secret"));
        assert!(!raw_custom.contains("vlm-hdr-secret"));

        // Omitting extra_headers keeps existing headers; passing {} clears them
        let kept: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "llm": { "temperature": 0.3 }
            })))
            .await;
        assert_eq!(
            kept.settings.llm.extra_header_names,
            vec!["x-custom-llm".to_owned()]
        );
        let cleared: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "llm": { "extra_headers": {} },
                "parser": { "vlm_extra_headers": {} }
            })))
            .await;
        assert!(cleared.settings.llm.extra_header_names.is_empty());
        assert!(cleared.settings.parser.vlm_extra_header_names.is_empty());

        // hybrid_min_conf and page_batch_size hot-reload, validate, and clear via null
        let hybrid_cfg: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "parser": {
                    "ocr_engine": "hybrid",
                    "hybrid_min_conf": 0.95,
                    "page_batch_size": 8
                }
            })))
            .await;
        assert_eq!(hybrid_cfg.settings.parser.ocr_engine, "hybrid");
        assert!((hybrid_cfg.settings.parser.hybrid_min_conf.unwrap() - 0.95).abs() < 1e-4);
        assert_eq!(hybrid_cfg.settings.parser.page_batch_size, 8);
        assert!(hybrid_cfg.reloaded.contains(&"parser".to_owned()));

        let bad_conf = h
            .http
            .put(h.url("/api/v1/settings"))
            .json(&json!({ "parser": { "hybrid_min_conf": 1.5 } }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_conf.status(), StatusCode::BAD_REQUEST);

        let cleared_conf: UpdateSettingsResponse = h
            .ok(h.http.put(h.url("/api/v1/settings")).json(&json!({
                "parser": { "hybrid_min_conf": null }
            })))
            .await;
        assert_eq!(cleared_conf.settings.parser.hybrid_min_conf, None);
    })
    .await;
}
