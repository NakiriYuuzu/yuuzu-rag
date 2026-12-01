use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use yuuzu_rag::AppError;
use yuuzu_rag::config::{
    AppConfig, ComputeDevice, DeviceProbe, DoclingOcrEngine, EmbeddingConfig, ParserConfig,
    RerankerConfig, ResolvedDevice, SparseConfig, resolve_device,
};
use yuuzu_rag::domain::{AclGroups, KbScope, RetrievalFilterSpec};
use yuuzu_rag::providers::{
    ChatMessage, ChatRole, NoopReranker, ProviderFactory, RerankCandidate, Reranker,
};
use yuuzu_rag::resilience::{
    BreakerState, CircuitBreaker, IngestGate, Jitter, QueryEmbedCache, RateLimiter, RetryPolicy,
};

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    let mut vars: HashMap<String, String> = [
        ("LLM_BASE_URL", "http://127.0.0.1:9/v1"),
        ("LLM_API_KEY", "sk-llm-secret"),
        ("LLM_MODEL", "test-llm"),
        ("EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1"),
        ("EMBEDDING_API_KEY", "sk-embed-secret"),
        ("EMBEDDING_MODEL", "test-embed"),
        ("EMBEDDING_DIM", "4"),
        ("QDRANT_URL", "http://127.0.0.1:6334"),
        ("HTTP_RETRY_BASE_DELAY_MS", "1"),
        ("HTTP_RETRY_MAX_DELAY_MS", "5"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    for (key, value) in pairs {
        vars.insert((*key).to_owned(), (*value).to_owned());
    }
    vars
}

fn without(mut vars: HashMap<String, String>, key: &str) -> HashMap<String, String> {
    vars.remove(key);
    vars
}

fn config_error(vars: &HashMap<String, String>) -> String {
    match AppConfig::from_map(vars) {
        Err(AppError::Config(message)) => message,
        Err(other) => panic!("expected AppError::Config, got {other:?}"),
        Ok(config) => panic!("expected configuration failure, got {config:?}"),
    }
}

#[test]
fn minimal_config_parses_with_documented_defaults() {
    let config = AppConfig::from_map(&env(&[])).expect("valid config");
    assert_eq!(config.compute_device, ComputeDevice::Auto);
    assert_eq!(config.sparse, SparseConfig::CjkNgram);
    assert!(matches!(
        config.parser,
        ParserConfig::Native {
            max_chunk_chars: 1200,
            chunk_overlap_chars: 150
        }
    ));
    assert!(
        matches!(config.reranker, RerankerConfig::None { default_score_threshold } if default_score_threshold == 0.0)
    );
    assert_eq!(config.embedding.dim().get(), 4);
    assert_eq!(config.qdrant.collection.as_str(), "yuuzu_rag_chunks");
    assert_eq!(config.limits.max_concurrent_ingest.get(), 4);
    assert_eq!(config.limits.max_upload_bytes.get(), 52_428_800);
    assert_eq!(config.limits.query_embed_cache_capacity, 512);
    assert_eq!(
        config.limits.query_embed_cache_ttl,
        Duration::from_secs(300)
    );
    assert_eq!(config.resilience.circuit_breaker_failure_threshold.get(), 5);
    assert_eq!(
        config.resilience.circuit_breaker_cooldown,
        Duration::from_secs(30)
    );
    assert_eq!(config.resilience.http_max_retries, 2);
    let EmbeddingConfig::OpenAiCompatible(embedding) = &config.embedding else {
        panic!("expected openai_compatible embedding");
    };
    assert!(!embedding.send_dimensions);
    assert_eq!(embedding.connect_timeout, Duration::from_secs(10));
    assert_eq!(embedding.timeout, Duration::from_secs(60));
}

#[test]
fn debug_output_never_contains_secrets() {
    let vars = env(&[(
        "LLM_EXTRA_HEADERS",
        r#"{"X-Proxy-Token":"hidden-proxy-token"}"#,
    )]);
    let rendered = format!("{:?}", AppConfig::from_map(&vars).expect("valid config"));
    assert!(!rendered.contains("sk-llm-secret"));
    assert!(!rendered.contains("sk-embed-secret"));
    assert!(!rendered.contains("hidden-proxy-token"));
    assert!(rendered.contains("x-proxy-token"));
}

#[test]
fn missing_embedding_base_url_fails() {
    let message = config_error(&without(env(&[]), "EMBEDDING_BASE_URL"));
    assert!(message.contains("EMBEDDING_BASE_URL"), "{message}");
}

#[test]
fn missing_embedding_model_fails() {
    let message = config_error(&without(env(&[]), "EMBEDDING_MODEL"));
    assert!(message.contains("EMBEDDING_MODEL"), "{message}");
}

#[test]
fn non_positive_embedding_dim_fails() {
    for dim in ["0", "-3"] {
        let message = config_error(&env(&[("EMBEDDING_DIM", dim)]));
        assert!(message.contains("EMBEDDING_DIM"), "{message}");
    }
}

#[test]
fn invalid_llm_extra_headers_fail() {
    for raw in [
        "{not json",
        r#"["X-A"]"#,
        r#""text""#,
        r#"{"X-A": 1}"#,
        r#"{"bad header": "v"}"#,
    ] {
        let message = config_error(&env(&[("LLM_EXTRA_HEADERS", raw)]));
        assert!(message.contains("LLM_EXTRA_HEADERS"), "{raw}: {message}");
    }
}

#[test]
fn valid_llm_extra_headers_parse() {
    let config = AppConfig::from_map(&env(&[("LLM_EXTRA_HEADERS", r#"{"X-Tenant":"acme"}"#)]))
        .expect("valid");
    let yuuzu_rag::config::LlmConfig::OpenAiCompatible(llm) = &config.llm;
    assert_eq!(
        llm.extra_headers
            .get("x-tenant")
            .and_then(|v| v.to_str().ok()),
        Some("acme")
    );
}

#[test]
fn docling_rejects_rapidocr() {
    let message = config_error(&env(&[
        ("PARSER_PROVIDER", "docling_serve"),
        ("DOCLING_SERVE_URL", "http://127.0.0.1:5001"),
        ("DOCLING_OCR_ENGINE", "rapidocr"),
    ]));
    assert!(message.contains("DOCLING_OCR_ENGINE"), "{message}");
    assert!(message.contains("rapidocr"), "{message}");
}

#[test]
fn docling_requires_url_and_accepts_allowed_engines() {
    let message = config_error(&env(&[("PARSER_PROVIDER", "docling_serve")]));
    assert!(message.contains("DOCLING_SERVE_URL"), "{message}");
    for (raw, engine) in [
        ("tesseract", DoclingOcrEngine::Tesseract),
        ("easyocr", DoclingOcrEngine::EasyOcr),
        ("ocrmac", DoclingOcrEngine::OcrMac),
    ] {
        let config = AppConfig::from_map(&env(&[
            ("PARSER_PROVIDER", "docling_serve"),
            ("DOCLING_SERVE_URL", "http://127.0.0.1:5001"),
            ("DOCLING_OCR_ENGINE", raw),
            ("DOCLING_OCR_LANG", "iso:zh-Hant, iso:en"),
        ]))
        .expect("valid docling config");
        let ParserConfig::DoclingServe(docling) = &config.parser else {
            panic!("expected docling parser");
        };
        assert_eq!(docling.ocr_engine, engine);
        assert_eq!(docling.ocr_lang, vec!["iso:zh-Hant", "iso:en"]);
    }
}

#[test]
fn sparse_provider_accepts_ngram_and_jieba_only() {
    let jieba = AppConfig::from_map(&env(&[("SPARSE_PROVIDER", "cjk_jieba")])).expect("valid");
    assert_eq!(jieba.sparse, SparseConfig::CjkJieba);
    let message = config_error(&env(&[("SPARSE_PROVIDER", "bm25")]));
    assert!(message.contains("SPARSE_PROVIDER"), "{message}");
}

#[test]
fn custom_reranker_requires_url_and_model() {
    let message = config_error(&env(&[
        ("RERANKER_PROVIDER", "custom_api"),
        ("RERANKER_MODEL", "m"),
    ]));
    assert!(message.contains("RERANKER_BASE_URL"), "{message}");
    let message = config_error(&env(&[
        ("RERANKER_PROVIDER", "custom_api"),
        ("RERANKER_BASE_URL", "http://127.0.0.1:9"),
    ]));
    assert!(message.contains("RERANKER_MODEL"), "{message}");
    let config = AppConfig::from_map(&env(&[
        ("RERANKER_PROVIDER", "custom_api"),
        ("RERANKER_BASE_URL", "http://127.0.0.1:9"),
        ("RERANKER_MODEL", "m"),
    ]))
    .expect("valid");
    assert_eq!(config.reranker.default_score_threshold(), 0.35);
}

#[cfg(not(feature = "local-models"))]
#[test]
fn local_providers_fail_without_local_models_feature() {
    let message = config_error(&env(&[("EMBEDDING_PROVIDER", "local")]));
    assert!(message.contains("EMBEDDING_PROVIDER=local"), "{message}");
    assert!(message.contains("local-models"), "{message}");
    let message = config_error(&env(&[
        ("RERANKER_PROVIDER", "local"),
        ("RERANKER_MODEL", "m"),
    ]));
    assert!(message.contains("RERANKER_PROVIDER=local"), "{message}");
    assert!(message.contains("local-models"), "{message}");
}

#[test]
fn invalid_scalars_fail_with_variable_name() {
    for (key, value) in [
        ("COMPUTE_DEVICE", "tpu"),
        ("LLM_TIMEOUT_SECS", "0"),
        ("QDRANT_CONNECT_TIMEOUT_SECS", "abc"),
        ("MAX_CONCURRENT_INGEST", "0"),
        ("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "0"),
        ("EMBEDDING_SEND_DIMENSIONS", "maybe"),
        ("LLM_TEMPERATURE", "9"),
        ("PARSER_CHUNK_OVERLAP_CHARS", "5000"),
        ("QDRANT_URL", "ftp://example.invalid"),
    ] {
        let message = config_error(&env(&[(key, value)]));
        assert!(message.contains(key), "{key}={value}: {message}");
    }
}

#[test]
fn auto_resolves_to_cpu_without_local_models() {
    assert_eq!(
        resolve_device(ComputeDevice::Auto, &DeviceProbe::default()).unwrap(),
        ResolvedDevice::Cpu
    );
    let gpu_present_but_no_feature = DeviceProbe {
        local_models: false,
        cuda_compiled: true,
        cuda_detected: true,
        mps_compiled: true,
        mps_detected: true,
    };
    assert_eq!(
        resolve_device(ComputeDevice::Auto, &gpu_present_but_no_feature).unwrap(),
        ResolvedDevice::Cpu
    );
    #[cfg(not(feature = "local-models"))]
    assert_eq!(
        AppConfig::from_map(&env(&[]))
            .unwrap()
            .resolve_device(&DeviceProbe::detect())
            .unwrap(),
        ResolvedDevice::Cpu
    );
}

#[test]
fn auto_prefers_cuda_then_mps_then_cpu() {
    let all = DeviceProbe {
        local_models: true,
        cuda_compiled: true,
        cuda_detected: true,
        mps_compiled: true,
        mps_detected: true,
    };
    assert_eq!(
        resolve_device(ComputeDevice::Auto, &all).unwrap(),
        ResolvedDevice::Cuda
    );
    let no_cuda_gpu = DeviceProbe {
        cuda_detected: false,
        ..all
    };
    assert_eq!(
        resolve_device(ComputeDevice::Auto, &no_cuda_gpu).unwrap(),
        ResolvedDevice::Mps
    );
    let cpu_only = DeviceProbe {
        cuda_detected: false,
        mps_detected: false,
        ..all
    };
    assert_eq!(
        resolve_device(ComputeDevice::Auto, &cpu_only).unwrap(),
        ResolvedDevice::Cpu
    );
    assert_eq!(
        resolve_device(ComputeDevice::Cpu, &all).unwrap(),
        ResolvedDevice::Cpu
    );
    assert_eq!(
        resolve_device(ComputeDevice::Mps, &all).unwrap(),
        ResolvedDevice::Mps
    );
}

#[test]
fn explicit_gpu_without_support_fails() {
    let none = DeviceProbe::default();
    assert!(matches!(
        resolve_device(ComputeDevice::Cuda, &none),
        Err(AppError::Config(_))
    ));
    assert!(matches!(
        resolve_device(ComputeDevice::Mps, &none),
        Err(AppError::Config(_))
    ));
    let compiled_no_gpu = DeviceProbe {
        local_models: true,
        cuda_compiled: true,
        ..DeviceProbe::default()
    };
    assert!(matches!(
        resolve_device(ComputeDevice::Cuda, &compiled_no_gpu),
        Err(AppError::Config(_))
    ));
}

#[test]
fn retrieval_filter_spec_detects_empty_access() {
    let blank_groups = RetrievalFilterSpec::new(vec![" ".into(), String::new()], None);
    assert!(blank_groups.user_groups.is_empty());
    assert!(blank_groups.is_empty_access());

    let empty_scope = RetrievalFilterSpec::new(vec!["hr".into()], Some(vec![]));
    assert_eq!(empty_scope.kb_scope, KbScope::Restricted(vec![]));
    assert!(empty_scope.is_empty_access());

    let blank_scope = RetrievalFilterSpec::new(vec!["hr".into()], Some(vec!["  ".into()]));
    assert!(blank_scope.is_empty_access());

    let all = RetrievalFilterSpec::new(vec![" hr ".into(), "hr".into(), "finance".into()], None);
    assert_eq!(all.user_groups, vec!["finance", "hr"]);
    assert_eq!(all.kb_scope, KbScope::AllAuthorized);
    assert!(!all.is_empty_access());

    let restricted = RetrievalFilterSpec::new(vec!["hr".into()], Some(vec!["kb-a".into()]));
    assert!(restricted.kb_scope.is_restricted_non_empty());
    assert!(!restricted.is_empty_access());
}

#[test]
fn acl_groups_reject_empty_and_parse_both_field_forms() {
    assert!(AclGroups::new(Vec::<String>::new()).is_err());
    assert!(AclGroups::parse_field(" , ").is_err());
    assert!(AclGroups::parse_field("[]").is_err());
    assert_eq!(
        AclGroups::parse_field(r#"["hr", " finance "]"#)
            .unwrap()
            .as_slice(),
        ["finance", "hr"]
    );
    assert_eq!(
        AclGroups::parse_field("hr, finance,hr").unwrap().as_slice(),
        ["finance", "hr"]
    );
}

#[test]
fn error_mapping_matches_api_contract() {
    let rate = AppError::TooManyRequests {
        retry_after_secs: 3,
    };
    assert_eq!(rate.status().as_u16(), 429);
    assert_eq!(rate.retry_after_secs(), Some(3));
    let body = serde_json::to_value(AppError::NotFound("chunk".into()).to_body()).unwrap();
    assert_eq!(body["error"]["code"], "NOT_FOUND");
    assert!(body["error"]["message"].as_str().unwrap().contains("chunk"));
    assert_eq!(
        AppError::CircuitOpen { provider: "llm" }.status().as_u16(),
        503
    );
    for status in [429, 502, 503, 504] {
        assert!(
            AppError::upstream_status("x", status, "").is_transient(),
            "{status}"
        );
    }
    for status in [400, 401, 403, 404, 422, 500] {
        assert!(
            !AppError::upstream_status("x", status, "").is_transient(),
            "{status}"
        );
    }
    for status in [429, 500, 501, 502, 503, 504] {
        assert!(
            AppError::upstream_status("x", status, "").is_circuit_failure(),
            "{status}"
        );
    }
    for status in [400, 401, 403, 404, 422] {
        assert!(
            !AppError::upstream_status("x", status, "").is_circuit_failure(),
            "{status}"
        );
    }
    assert!(AppError::invalid_response("x", "garbage").is_circuit_failure());
    assert!(
        AppError::UpstreamTransport {
            provider: "x",
            message: "refused".into(),
            timed_out: false,
        }
        .is_circuit_failure()
    );
    assert!(!AppError::BadRequest("x".into()).is_circuit_failure());
}

#[test]
fn retry_backoff_is_exponential_capped_and_jittered() {
    let mut policy = RetryPolicy::new(3, Duration::from_millis(100), Duration::from_millis(350));
    policy.jitter = Jitter::None;
    assert_eq!(policy.backoff(0, 0.9), Duration::from_millis(100));
    assert_eq!(policy.backoff(1, 0.9), Duration::from_millis(200));
    assert_eq!(policy.backoff(2, 0.9), Duration::from_millis(350));
    policy.jitter = Jitter::Equal;
    assert_eq!(policy.backoff(1, 0.0), Duration::from_millis(100));
    assert_eq!(policy.backoff(1, 1.0), Duration::from_millis(200));
}

#[tokio::test]
async fn retry_policy_retries_only_transient_errors() {
    let policy = RetryPolicy::new(2, Duration::from_millis(1), Duration::from_millis(2));
    let attempts = AtomicUsize::new(0);
    let result: Result<(), AppError> = policy
        .run(|| async {
            attempts.fetch_add(1, Ordering::SeqCst);
            Err(AppError::upstream_status("x", 422, "bad"))
        })
        .await;
    assert!(result.is_err());
    assert_eq!(attempts.load(Ordering::SeqCst), 1);

    let attempts = AtomicUsize::new(0);
    let result: Result<(), AppError> = policy
        .run(|| async {
            attempts.fetch_add(1, Ordering::SeqCst);
            Err(AppError::upstream_status("x", 504, "slow"))
        })
        .await;
    assert!(result.is_err());
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
}

async fn fail_with(breaker: &CircuitBreaker, status: u16) {
    let _ = breaker
        .call(async { Err::<(), _>(AppError::upstream_status("x", status, "")) })
        .await;
}

#[tokio::test]
async fn circuit_breaker_counts_http_500_and_mixed_5xx_as_failures() {
    let threshold = NonZeroU32::new(3).unwrap();
    let breaker = CircuitBreaker::new("x", threshold, Duration::from_secs(60));
    for _ in 0..2 {
        fail_with(&breaker, 500).await;
        assert_eq!(breaker.state(), BreakerState::Closed);
    }
    fail_with(&breaker, 500).await;
    assert_eq!(breaker.state(), BreakerState::Open, "3 x HTTP 500 trips");

    let mixed = CircuitBreaker::new("x", threshold, Duration::from_secs(60));
    fail_with(&mixed, 503).await;
    fail_with(&mixed, 500).await;
    assert_eq!(mixed.state(), BreakerState::Closed);
    fail_with(&mixed, 503).await;
    assert_eq!(mixed.state(), BreakerState::Open, "503/500/503 trips");
}

#[tokio::test]
async fn circuit_breaker_client_errors_neither_trip_nor_reset_the_streak() {
    let breaker = CircuitBreaker::new("x", NonZeroU32::new(2).unwrap(), Duration::from_secs(60));
    for _ in 0..10 {
        fail_with(&breaker, 400).await;
    }
    assert_eq!(breaker.state(), BreakerState::Closed);
    fail_with(&breaker, 500).await;
    fail_with(&breaker, 404).await;
    fail_with(&breaker, 422).await;
    assert_eq!(breaker.state(), BreakerState::Closed);
    fail_with(&breaker, 500).await;
    assert_eq!(
        breaker.state(),
        BreakerState::Open,
        "client errors between two 500s must not reset the streak"
    );

    let reset = CircuitBreaker::new("x", NonZeroU32::new(2).unwrap(), Duration::from_secs(60));
    fail_with(&reset, 500).await;
    reset.call(async { Ok::<_, AppError>(()) }).await.unwrap();
    fail_with(&reset, 500).await;
    assert_eq!(reset.state(), BreakerState::Closed, "success resets");
}

#[tokio::test]
async fn circuit_breaker_ignores_non_transient_failures() {
    let breaker = CircuitBreaker::new("x", NonZeroU32::new(1).unwrap(), Duration::from_secs(60));
    let _ = breaker
        .call(async { Err::<(), _>(AppError::upstream_status("x", 400, "")) })
        .await;
    assert_eq!(breaker.state(), BreakerState::Closed);
    let _ = breaker
        .call(async { Err::<(), _>(AppError::upstream_status("x", 503, "")) })
        .await;
    assert_eq!(breaker.state(), BreakerState::Open);
    let rejected = breaker.call(async { Ok::<_, AppError>(()) }).await;
    assert!(matches!(
        rejected,
        Err(AppError::CircuitOpen { provider: "x" })
    ));
}

#[test]
fn query_cache_evicts_least_recently_used() {
    let cache = QueryEmbedCache::new(2, Duration::from_secs(60));
    cache.insert("a".into(), vec![1.0]);
    cache.insert("b".into(), vec![2.0]);
    assert_eq!(cache.get("a"), Some(vec![1.0]));
    cache.insert("c".into(), vec![3.0]);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.get("b"), None);
    assert_eq!(cache.get("a"), Some(vec![1.0]));
    assert_eq!(cache.get("c"), Some(vec![3.0]));
}

#[tokio::test]
async fn query_cache_expires_entries_after_ttl() {
    let cache = QueryEmbedCache::new(4, Duration::from_millis(40));
    cache.insert("q".into(), vec![1.0]);
    assert_eq!(cache.get("q"), Some(vec![1.0]));
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(cache.get("q"), None);
    assert!(cache.is_empty());
}

#[test]
fn query_cache_with_zero_capacity_is_disabled() {
    let cache = QueryEmbedCache::new(0, Duration::from_secs(60));
    assert!(!cache.is_enabled());
    cache.insert("q".into(), vec![1.0]);
    assert_eq!(cache.get("q"), None);
    assert!(cache.is_empty());
}

#[tokio::test]
async fn ingest_gate_enforces_concurrency_limit() {
    let gate = IngestGate::new(NonZeroUsize::new(2).unwrap());
    let first = gate.try_acquire().expect("first permit");
    let _second = gate.try_acquire().expect("second permit");
    let rejected = gate.try_acquire().expect_err("third must be rejected");
    assert_eq!(rejected.status().as_u16(), 429);
    assert!(rejected.retry_after_secs().is_some());
    drop(first);
    assert_eq!(gate.available(), 1);
    let _third = gate.try_acquire().expect("permit released");
}

#[test]
fn rate_limiter_disabled_at_zero_and_limits_burst() {
    let disabled = RateLimiter::new(0, 0);
    assert!(!disabled.is_enabled());
    assert!((0..1000).all(|_| disabled.try_acquire().is_ok()));
    let limiter = RateLimiter::new(1, 3);
    assert!((0..3).all(|_| limiter.try_acquire().is_ok()));
    let rejected = limiter.try_acquire().expect_err("burst exhausted");
    assert_eq!(rejected.retry_after_secs(), Some(1));
}

#[tokio::test]
async fn noop_reranker_preserves_order_and_scores() {
    let reranker = NoopReranker::new(0.0);
    let candidates = [
        RerankCandidate {
            text: "a",
            score: 0.9,
        },
        RerankCandidate {
            text: "b",
            score: 0.4,
        },
        RerankCandidate {
            text: "c",
            score: 0.7,
        },
    ];
    let hits = reranker.rerank("q", &candidates, 2).await.unwrap();
    assert_eq!(
        hits.iter().map(|h| (h.index, h.score)).collect::<Vec<_>>(),
        vec![(0, 0.9), (1, 0.4)]
    );
    assert_eq!(reranker.circuit_state(), None);
}

#[derive(Debug, Clone)]
struct Recorded {
    path: String,
    headers: HashMap<String, String>,
    body: Value,
}

type Handler = Arc<dyn Fn(usize, &Recorded) -> (u16, Value) + Send + Sync>;

struct MockServer {
    base: String,
    requests: Arc<Mutex<Vec<Recorded>>>,
}

impl MockServer {
    async fn start(
        handler: impl Fn(usize, &Recorded) -> (u16, Value) + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock server");
        let base = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let handler: Handler = Arc::new(handler);
        let recorded = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let handler = Arc::clone(&handler);
                let recorded = Arc::clone(&recorded);
                tokio::spawn(serve_one(stream, handler, recorded));
            }
        });
        Self { base, requests }
    }

    fn count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }
}

async fn serve_one(mut stream: TcpStream, handler: Handler, recorded: Arc<Mutex<Vec<Recorded>>>) {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let read = stream.read(&mut chunk).await.expect("read request");
        if read == 0 {
            return;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break position + 4;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let path = lines.next().unwrap().split(' ').nth(1).unwrap().to_owned();
    let headers: HashMap<String, String> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    let length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    while buffer.len() < header_end + length {
        let read = stream.read(&mut chunk).await.expect("read body");
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body =
        serde_json::from_slice(&buffer[header_end..header_end + length]).unwrap_or(Value::Null);
    let request = Recorded {
        path,
        headers,
        body,
    };
    let index = {
        let mut all = recorded.lock().unwrap();
        all.push(request.clone());
        all.len() - 1
    };
    let (status, payload) = handler(index, &request);
    let payload = payload.to_string();
    let response = format!(
        "HTTP/1.1 {status} MOCK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(response.as_bytes())
        .await
        .expect("write response");
    stream.shutdown().await.ok();
}

fn embedding_handler(dim: usize) -> impl Fn(usize, &Recorded) -> (u16, Value) + Send + Sync {
    move |_, request| {
        let inputs = request.body["input"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .rev()
            .map(|(index, text)| {
                let id: f32 = text
                    .as_str()
                    .unwrap()
                    .trim_start_matches('t')
                    .parse()
                    .unwrap();
                json!({ "index": index, "embedding": vec![id; dim] })
            })
            .collect();
        (200, json!({ "data": data }))
    }
}

fn texts(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("t{i}")).collect()
}

#[tokio::test]
async fn embedder_batches_orders_and_omits_dimensions_by_default() {
    let server = MockServer::start(embedding_handler(4)).await;
    let config = AppConfig::from_map(&env(&[
        ("EMBEDDING_BASE_URL", &format!("{}/v1", server.base)),
        ("EMBEDDING_BATCH_SIZE", "2"),
    ]))
    .unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    assert_eq!(embedder.dim(), 4);
    let vectors = embedder.embed_documents(&texts(5)).await.unwrap();
    assert_eq!(
        vectors,
        (0..5).map(|i| vec![i as f32; 4]).collect::<Vec<_>>()
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests
            .iter()
            .map(|r| r.body["input"].as_array().unwrap().len())
            .collect::<Vec<_>>(),
        vec![2, 2, 1]
    );
    for request in &requests {
        assert_eq!(request.path, "/v1/embeddings");
        assert_eq!(request.body["model"], "test-embed");
        assert!(
            request.body.get("dimensions").is_none(),
            "dimensions must not be sent by default"
        );
        assert_eq!(request.headers["authorization"], "Bearer sk-embed-secret");
    }
}

#[tokio::test]
async fn embedder_sends_dimensions_only_when_enabled() {
    let server = MockServer::start(embedding_handler(4)).await;
    let config = AppConfig::from_map(&env(&[
        ("EMBEDDING_BASE_URL", &server.base),
        ("EMBEDDING_SEND_DIMENSIONS", "true"),
    ]))
    .unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    embedder.embed_documents(&texts(1)).await.unwrap();
    assert_eq!(server.requests()[0].body["dimensions"], 4);
}

#[tokio::test]
async fn embedder_rejects_dimension_mismatch() {
    let server = MockServer::start(embedding_handler(3)).await;
    let config = AppConfig::from_map(&env(&[("EMBEDDING_BASE_URL", &server.base)])).unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    let error = embedder
        .embed_documents(&texts(2))
        .await
        .expect_err("dimension mismatch");
    let AppError::UpstreamInvalidResponse { message, .. } = &error else {
        panic!("expected invalid response, got {error:?}");
    };
    assert!(message.contains("EMBEDDING_DIM=4"), "{message}");
    assert_eq!(server.count(), 1, "invalid responses must not be retried");
}

#[tokio::test]
async fn embedder_rejects_wrong_vector_count() {
    let server = MockServer::start(|_, _| {
        (
            200,
            json!({ "data": [{ "index": 0, "embedding": [0.0, 0.0, 0.0, 0.0] }] }),
        )
    })
    .await;
    let config = AppConfig::from_map(&env(&[("EMBEDDING_BASE_URL", &server.base)])).unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    let error = embedder
        .embed_documents(&texts(2))
        .await
        .expect_err("count mismatch");
    assert!(
        matches!(error, AppError::UpstreamInvalidResponse { .. }),
        "{error:?}"
    );
}

#[tokio::test]
async fn embedder_caches_query_vectors() {
    let server = MockServer::start(embedding_handler(4)).await;
    let config = AppConfig::from_map(&env(&[("EMBEDDING_BASE_URL", &server.base)])).unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    let first = embedder.embed_query("t7").await.unwrap();
    let second = embedder.embed_query("t7").await.unwrap();
    assert_eq!(first, vec![7.0; 4]);
    assert_eq!(first, second);
    assert_eq!(server.count(), 1);

    let uncached_server = MockServer::start(embedding_handler(4)).await;
    let uncached = AppConfig::from_map(&env(&[
        ("EMBEDDING_BASE_URL", &uncached_server.base),
        ("QUERY_EMBED_CACHE_CAPACITY", "0"),
    ]))
    .unwrap();
    let embedder = ProviderFactory::embedder(&uncached, ResolvedDevice::Cpu).unwrap();
    embedder.embed_query("t7").await.unwrap();
    embedder.embed_query("t7").await.unwrap();
    assert_eq!(uncached_server.count(), 2);
}

#[tokio::test]
async fn chat_llm_sends_auth_extra_headers_and_parses_content() {
    let server = MockServer::start(|_, _| {
        (
            200,
            json!({ "choices": [{ "message": { "role": "assistant", "content": "answer [1]" } }] }),
        )
    })
    .await;
    let config = AppConfig::from_map(&env(&[
        ("LLM_BASE_URL", &format!("{}/v1/", server.base)),
        ("LLM_EXTRA_HEADERS", r#"{"X-Tenant":"acme"}"#),
        ("LLM_TEMPERATURE", "0.5"),
    ]))
    .unwrap();
    let llm = ProviderFactory::llm(&config).unwrap();
    let answer = llm
        .complete(&[
            ChatMessage::new(ChatRole::System, "rules"),
            ChatMessage::new(ChatRole::User, "question"),
        ])
        .await
        .unwrap();
    assert_eq!(answer, "answer [1]");
    let request = &server.requests()[0];
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.headers["authorization"], "Bearer sk-llm-secret");
    assert_eq!(request.headers["x-tenant"], "acme");
    assert_eq!(request.body["model"], "test-llm");
    assert_eq!(request.body["temperature"], 0.5);
    assert_eq!(
        request.body["messages"][0],
        json!({ "role": "system", "content": "rules" })
    );
    assert_eq!(llm.circuit_state(), Some(BreakerState::Closed));
}

fn reranker_config(base_url: &str, extra: &[(&str, &str)]) -> AppConfig {
    let mut pairs = vec![
        ("RERANKER_PROVIDER", "custom_api"),
        ("RERANKER_BASE_URL", base_url),
        ("RERANKER_MODEL", "test-rerank"),
        ("RERANKER_API_KEY", "rr-key"),
    ];
    pairs.extend_from_slice(extra);
    AppConfig::from_map(&env(&pairs)).unwrap()
}

const CANDIDATES: [RerankCandidate<'static>; 3] = [
    RerankCandidate {
        text: "doc-a",
        score: 0.1,
    },
    RerankCandidate {
        text: "doc-b",
        score: 0.2,
    },
    RerankCandidate {
        text: "doc-c",
        score: 0.3,
    },
];

#[tokio::test]
async fn reranker_parses_relevance_score_and_sorts() {
    let server = MockServer::start(|_, _| {
        (
            200,
            json!({ "results": [
            { "index": 0, "relevance_score": 0.2 },
            { "index": 2, "relevance_score": 0.9 },
            { "index": 1, "relevance_score": 0.5 }
        ] }),
        )
    })
    .await;
    let reranker = ProviderFactory::reranker(
        &reranker_config(&format!("{}/v1", server.base), &[]),
        ResolvedDevice::Cpu,
    )
    .unwrap();
    let hits = reranker.rerank("q", &CANDIDATES, 2).await.unwrap();
    assert_eq!(
        hits.iter().map(|h| (h.index, h.score)).collect::<Vec<_>>(),
        vec![(2, 0.9), (1, 0.5)]
    );
    let request = &server.requests()[0];
    assert_eq!(request.path, "/v1/rerank");
    assert_eq!(request.headers["authorization"], "Bearer rr-key");
    assert_eq!(
        request.body,
        json!({ "model": "test-rerank", "query": "q", "documents": ["doc-a", "doc-b", "doc-c"], "top_n": 2 })
    );
    assert_eq!(reranker.default_score_threshold(), 0.35);
}

#[tokio::test]
async fn reranker_parses_score_field_and_full_rerank_url() {
    let server = MockServer::start(|_, _| {
        (
            200,
            json!({ "results": [{ "index": 1, "score": 0.8 }, { "index": 0, "score": 0.6 }] }),
        )
    })
    .await;
    let reranker = ProviderFactory::reranker(
        &reranker_config(&format!("{}/custom/rerank", server.base), &[]),
        ResolvedDevice::Cpu,
    )
    .unwrap();
    let hits = reranker.rerank("q", &CANDIDATES[..2], 5).await.unwrap();
    assert_eq!(
        hits.iter().map(|h| (h.index, h.score)).collect::<Vec<_>>(),
        vec![(1, 0.8), (0, 0.6)]
    );
    assert_eq!(server.requests()[0].path, "/custom/rerank");
    assert_eq!(server.requests()[0].body["top_n"], 2);
}

#[tokio::test]
async fn reranker_rejects_out_of_bounds_index() {
    let server = MockServer::start(|_, _| {
        (
            200,
            json!({ "results": [{ "index": 3, "relevance_score": 0.8 }] }),
        )
    })
    .await;
    let reranker =
        ProviderFactory::reranker(&reranker_config(&server.base, &[]), ResolvedDevice::Cpu)
            .unwrap();
    let error = reranker
        .rerank("q", &CANDIDATES, 3)
        .await
        .expect_err("out of bounds");
    let AppError::UpstreamInvalidResponse { message, .. } = &error else {
        panic!("expected invalid response, got {error:?}");
    };
    assert!(message.contains("out of bounds"), "{message}");
}

#[tokio::test]
async fn reranker_does_not_retry_client_errors() {
    let server = MockServer::start(|_, _| (400, json!({ "error": "bad request" }))).await;
    let reranker =
        ProviderFactory::reranker(&reranker_config(&server.base, &[]), ResolvedDevice::Cpu)
            .unwrap();
    let error = reranker
        .rerank("q", &CANDIDATES, 3)
        .await
        .expect_err("400 must fail");
    assert!(
        matches!(error, AppError::UpstreamStatus { status: 400, .. }),
        "{error:?}"
    );
    assert_eq!(server.count(), 1);
    assert_eq!(reranker.circuit_state(), Some(BreakerState::Closed));
}

#[tokio::test]
async fn reranker_retries_service_unavailable() {
    let server = MockServer::start(|index, _| {
        if index == 0 {
            (503, json!({ "error": "warming up" }))
        } else {
            (
                200,
                json!({ "results": [{ "index": 0, "relevance_score": 0.7 }] }),
            )
        }
    })
    .await;
    let reranker =
        ProviderFactory::reranker(&reranker_config(&server.base, &[]), ResolvedDevice::Cpu)
            .unwrap();
    let hits = reranker.rerank("q", &CANDIDATES, 1).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(server.count(), 2);
}

#[tokio::test]
async fn reranker_circuit_opens_then_recovers_through_half_open_probe() {
    let server = MockServer::start(|index, _| {
        if index < 2 {
            (503, json!({ "error": "down" }))
        } else {
            (
                200,
                json!({ "results": [{ "index": 0, "relevance_score": 0.7 }] }),
            )
        }
    })
    .await;
    let config = reranker_config(
        &server.base,
        &[
            ("HTTP_MAX_RETRIES", "0"),
            ("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2"),
            ("CIRCUIT_BREAKER_COOLDOWN_SECS", "1"),
        ],
    );
    let reranker = ProviderFactory::reranker(&config, ResolvedDevice::Cpu).unwrap();
    for _ in 0..2 {
        let error = reranker.rerank("q", &CANDIDATES, 1).await.expect_err("503");
        assert!(
            matches!(error, AppError::UpstreamStatus { status: 503, .. }),
            "{error:?}"
        );
    }
    assert_eq!(reranker.circuit_state(), Some(BreakerState::Open));
    let rejected = reranker
        .rerank("q", &CANDIDATES, 1)
        .await
        .expect_err("circuit open");
    assert!(
        matches!(rejected, AppError::CircuitOpen { .. }),
        "{rejected:?}"
    );
    assert_eq!(rejected.status().as_u16(), 503);
    assert_eq!(server.count(), 2, "open circuit must not reach upstream");

    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(reranker.circuit_state(), Some(BreakerState::HalfOpen));
    let hits = reranker
        .rerank("q", &CANDIDATES, 1)
        .await
        .expect("probe succeeds");
    assert_eq!(hits.len(), 1);
    assert_eq!(server.count(), 3);
    assert_eq!(reranker.circuit_state(), Some(BreakerState::Closed));
}

#[test]
fn factory_builds_all_default_providers() {
    let config = AppConfig::from_map(&env(&[])).unwrap();
    let device = config.resolve_device(&DeviceProbe::default()).unwrap();
    let providers = ProviderFactory::build(&config, device).unwrap();
    assert_eq!(providers.llm.kind(), "openai_compatible");
    assert_eq!(providers.embedder.kind(), "openai_compatible");
    assert_eq!(providers.reranker.kind(), "none");
    assert_eq!(providers.reranker.default_score_threshold(), 0.0);
}

#[test]
fn model_origin_policy_rejects_excluded_models_for_every_provider() {
    let reranker = [
        ("RERANKER_PROVIDER", "custom_api"),
        ("RERANKER_BASE_URL", "http://127.0.0.1:9"),
        ("RERANKER_MODEL", "rerank-v3.5"),
    ];
    let with_reranker = |pairs: &[(&'static str, &'static str)]| {
        let mut all = reranker.to_vec();
        all.extend_from_slice(pairs);
        env(&all)
    };
    for (variable, model) in [
        ("LLM_MODEL", "Qwen/Qwen2.5-72B"),
        ("LLM_MODEL", "deepseek-chat"),
        ("EMBEDDING_MODEL", "BAAI/bge-m3"),
        ("EMBEDDING_MODEL", "intfloat/multilingual-e5-large"),
        ("EMBEDDING_MODEL", "Alibaba-NLP/gte-Qwen2-7B-instruct"),
        (
            "RERANKER_MODEL",
            "Alibaba-NLP/gte-multilingual-reranker-base",
        ),
        ("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
    ] {
        let message = config_error(&with_reranker(&[(variable, model)]));
        assert!(
            message.contains(variable) && message.contains("model-origin policy"),
            "{variable}={model}: {message}"
        );
    }
    for (variable, model) in [
        ("LLM_MODEL", "gpt-4o"),
        ("LLM_MODEL", "claude-sonnet-4-5"),
        ("LLM_MODEL", "gemini-2.5-pro"),
        ("EMBEDDING_MODEL", "text-embedding-3-large"),
        ("EMBEDDING_MODEL", "embed-multilingual-v3.0"),
        ("EMBEDDING_MODEL", "gemini-embedding-001"),
        ("EMBEDDING_MODEL", "voyage-3"),
        ("EMBEDDING_MODEL", "jina-embeddings-v3"),
        ("EMBEDDING_MODEL", "Snowflake/snowflake-arctic-embed-l-v2.0"),
        ("EMBEDDING_MODEL", "nomic-ai/nomic-embed-text-v1.5"),
        ("EMBEDDING_MODEL", "google/embeddinggemma-300m"),
        ("RERANKER_MODEL", "rerank-2"),
        (
            "RERANKER_MODEL",
            "jinaai/jina-reranker-v2-base-multilingual",
        ),
    ] {
        AppConfig::from_map(&with_reranker(&[(variable, model)]))
            .unwrap_or_else(|error| panic!("{variable}={model} must pass: {error}"));
    }
}

#[tokio::test]
async fn embedder_rejects_non_finite_coordinates_without_caching_them() {
    let server = MockServer::start(|index, _| {
        let embedding = if index == 0 {
            json!([1e39, 0.0, 0.0, 0.0])
        } else {
            json!([0.5, 0.5, 0.5, 0.5])
        };
        (
            200,
            json!({ "data": [{ "index": 0, "embedding": embedding }] }),
        )
    })
    .await;
    let config = AppConfig::from_map(&env(&[("EMBEDDING_BASE_URL", &server.base)])).unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    let error = embedder
        .embed_query("q")
        .await
        .expect_err("an overflowing coordinate must be rejected");
    assert!(
        matches!(&error, AppError::UpstreamInvalidResponse { message, .. } if message.contains("non-finite")),
        "{error:?}"
    );
    assert_eq!(error.status().as_u16(), 502);
    assert_eq!(error.code(), "UPSTREAM_INVALID_RESPONSE");
    let vector = embedder.embed_query("q").await.unwrap();
    assert_eq!(vector, vec![0.5; 4]);
    assert_eq!(server.count(), 2, "the rejected vector must not be cached");
}

#[tokio::test]
async fn embedder_url_keeps_base_query_string() {
    let server = MockServer::start(embedding_handler(4)).await;
    let config = AppConfig::from_map(&env(&[(
        "EMBEDDING_BASE_URL",
        &format!("{}/v1/?api-version=2024", server.base),
    )]))
    .unwrap();
    let embedder = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    embedder.embed_documents(&texts(1)).await.unwrap();
    assert_eq!(server.requests()[0].path, "/v1/embeddings?api-version=2024");
}

#[tokio::test]
async fn reranker_http_500_is_not_retried_but_opens_the_circuit() {
    let server = MockServer::start(|_, _| (500, json!({ "error": "boom" }))).await;
    let config = reranker_config(
        &server.base,
        &[
            ("HTTP_MAX_RETRIES", "2"),
            ("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "2"),
        ],
    );
    let reranker = ProviderFactory::reranker(&config, ResolvedDevice::Cpu).unwrap();
    for attempt in 1..=2 {
        let error = reranker.rerank("q", &CANDIDATES, 1).await.expect_err("500");
        assert!(
            matches!(error, AppError::UpstreamStatus { status: 500, .. }),
            "{error:?}"
        );
        assert_eq!(server.count(), attempt, "HTTP 500 must not be retried");
    }
    assert_eq!(reranker.circuit_state(), Some(BreakerState::Open));
    let rejected = reranker
        .rerank("q", &CANDIDATES, 1)
        .await
        .expect_err("open");
    assert!(
        matches!(rejected, AppError::CircuitOpen { .. }),
        "{rejected:?}"
    );
    assert_eq!(server.count(), 2);
}

#[tokio::test]
async fn custom_provider_allows_any_model_optional_key_and_sends_extra_headers() {
    let server = MockServer::start(|_, req| {
        if req.path.ends_with("/chat/completions") {
            (
                200,
                json!({ "choices": [{ "message": { "content": "ok-custom-llm" } }] }),
            )
        } else if req.path.ends_with("/embeddings") {
            (
                200,
                json!({ "data": [{ "index": 0, "embedding": [0.25, 0.5, 0.75, 1.0] }] }),
            )
        } else {
            (
                200,
                json!({ "results": [{ "index": 0, "relevance_score": 0.91 }] }),
            )
        }
    })
    .await;

    let mut vars = env(&[
        ("LLM_PROVIDER", "custom_provider"),
        ("LLM_BASE_URL", &format!("{}/v1", server.base)),
        ("LLM_MODEL", "Qwen/Qwen2.5-72B-Instruct"),
        ("LLM_EXTRA_HEADERS", r#"{"X-Llm-Tenant":"alpha"}"#),
        ("EMBEDDING_PROVIDER", "custom_provider"),
        ("EMBEDDING_BASE_URL", &format!("{}/v1", server.base)),
        ("EMBEDDING_MODEL", "BAAI/bge-m3"),
        ("EMBEDDING_EXTRA_HEADERS", r#"{"X-Emb-Key":"secret-emb"}"#),
        ("RERANKER_PROVIDER", "custom_provider"),
        ("RERANKER_BASE_URL", &format!("{}/v1", server.base)),
        ("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        ("RERANKER_EXTRA_HEADERS", r#"{"X-Rr-Key":"secret-rr"}"#),
        ("PARSER_PROVIDER", "docling_serve"),
        ("DOCLING_SERVE_URL", "http://127.0.0.1:5001"),
        ("DOCLING_OCR_ENGINE", "vlm_api"),
        ("DOCLING_VLM_API_URL", "http://127.0.0.1:11434/v1"),
        ("DOCLING_VLM_API_MODEL", "qwen2.5-vl-72b"),
        ("DOCLING_VLM_CUSTOM_PROVIDER", "true"),
        ("DOCLING_VLM_EXTRA_HEADERS", r#"{"X-Vlm-Key":"secret-vlm"}"#),
    ]);
    vars.remove("LLM_API_KEY");
    vars.remove("EMBEDDING_API_KEY");
    vars.remove("RERANKER_API_KEY");

    let config = AppConfig::from_map(&vars).expect("custom_provider accepts any model without key");
    assert_eq!(config.llm.kind(), "custom_provider");
    assert_eq!(config.embedding.kind(), "custom_provider");
    assert_eq!(config.reranker.kind(), "custom_provider");

    // Debug output must redact header values while keeping header names
    let rendered = format!("{config:?}");
    for secret in ["secret-emb", "secret-rr", "secret-vlm"] {
        assert!(
            !rendered.contains(secret),
            "secret leaked in Debug: {secret}"
        );
    }
    for name in ["x-llm-tenant", "x-emb-key", "x-rr-key", "x-vlm-key"] {
        assert!(
            rendered.contains(name),
            "header name missing in Debug: {name}"
        );
    }

    let llm = ProviderFactory::llm(&config).unwrap();
    let emb = ProviderFactory::embedder(&config, ResolvedDevice::Cpu).unwrap();
    let rr = ProviderFactory::reranker(&config, ResolvedDevice::Cpu).unwrap();
    assert_eq!(llm.kind(), "custom_provider");
    assert_eq!(emb.kind(), "custom_provider");
    assert_eq!(rr.kind(), "custom_provider");

    let reply = llm
        .complete(&[ChatMessage {
            role: ChatRole::User,
            content: "hi".to_owned(),
        }])
        .await
        .unwrap();
    assert_eq!(reply, "ok-custom-llm");
    let vecs = emb.embed_documents(&texts(1)).await.unwrap();
    assert_eq!(vecs, vec![vec![0.25, 0.5, 0.75, 1.0]]);
    let hits = rr.rerank("q", &CANDIDATES[..1], 1).await.unwrap();
    assert_eq!(hits.len(), 1);

    let reqs = server.requests();
    assert_eq!(reqs.len(), 3);
    assert_eq!(
        reqs[0].headers.get("x-llm-tenant").map(String::as_str),
        Some("alpha")
    );
    assert!(!reqs[0].headers.contains_key("authorization"));
    assert_eq!(
        reqs[1].headers.get("x-emb-key").map(String::as_str),
        Some("secret-emb")
    );
    assert!(!reqs[1].headers.contains_key("authorization"));
    assert_eq!(
        reqs[2].headers.get("x-rr-key").map(String::as_str),
        Some("secret-rr")
    );
    assert!(!reqs[2].headers.contains_key("authorization"));

    // Invalid extra headers JSON is rejected at config boundary
    let bad_headers = env(&[("EMBEDDING_EXTRA_HEADERS", r#"{"X-Bad":123}"#)]);
    let msg = config_error(&bad_headers);
    assert!(msg.contains("EMBEDDING_EXTRA_HEADERS"), "{msg}");
}
