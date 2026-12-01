//! Property-based regression tests (`proptest`) covering historical bugs fixed
//! in `yuuzu-rag`, plus equivalence proofs for performance optimizations.
//!
//! Mapping to `/interrogate` findings (F1-F7) and live/Phase 1-4 fixes:
//! - F1 (PATCH lost-update / zombie race): tested against real `RagEngine` + Qdrant in
//!   `tests/integration_acl_kb.rs::concurrent_chunk_writers_serialize_per_filename`.
//! - F2 (HTTP 500 circuit breaker & 4xx neutrality): `prop_bug2_circuit_breaker_500_trips_and_4xx_is_neutral`.
//! - F3 (Inf/NaN embedding accepted & cached): `prop_bug3_non_finite_embedding_rejected_and_never_cached`.
//! - F4 (Pre-body IngestGate 429 & permit conservation): `prop_bug5_ingest_gate_conserves_permits_and_rejects_when_full`
//!   (+ live HTTP body-rejection test in `tests/integration_acl_kb.rs::full_ingest_gate_rejects_upload_before_reading_the_body`).
//! - F5 (Schema drift & config bounds): `prop_bug6_config_rejects_invalid_dim_and_chunk_overlap`
//!   (+ live Qdrant Distance/PayloadSchemaType/is_tenant drift test in `tests/integration_acl_kb.rs::startup_fails_fast_on_distance_or_payload_index_drift`).
//! - F6 (Model-origin exclusion across all providers): `prop_bug7_and_bug8_excluded_models_rejected_all_providers_no_double_prefix`.
//! - F7 (URL query-string & trailing-slash preservation): `prop_bug4_endpoint_preserves_query_string_and_trims_slashes`
//!   and `prop_bug4_random_base_urls_preserve_query_and_suffix`.
//! - Live/Phase 1-4 fixes (#8-#17): double-prefix error (#8), Docling `ocr_preset` (#9),
//!   device resolution matrix (#10), sparse scanner exactness & 1.11M Unicode scalar parity (#11),
//!   NaN threshold filter (#12), citation dedup/bounds (#13), empty ACL/KB scope (#14),
//!   Markdown table-safe splitting (#15), O(1) arena LRU cache parity (#16), retry backoff overflow (#17).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;
use std::time::Duration;

use proptest::prelude::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use url::Url;
use uuid::Uuid;

use yuuzu_rag::config::{
    AppConfig, ComputeDevice, DeviceProbe, DoclingOcrEngine, DoclingServeConfig, DoclingTableMode,
    OpenAiEmbeddingConfig, ResilienceConfig, ResolvedDevice, SparseConfig, resolve_device,
};
use yuuzu_rag::domain::{
    BBox, ChunkMetadata, KbScope, NonEmptyString, RetrievalFilterSpec, RetrievedChunk,
    normalize_groups,
};
use yuuzu_rag::error::AppError;
use yuuzu_rag::filters::{extract_citations, filter_by_threshold};
use yuuzu_rag::parser::docling::DoclingServeParser;
use yuuzu_rag::parser::{DocIdMode, DocumentParser, RawParsedChunk, doc_id_for, split_oversized};
use yuuzu_rag::providers::{CachedDenseEmbedder, DenseEmbedder, OpenAiDenseEmbedder};
use yuuzu_rag::resilience::{
    BreakerState, CircuitBreaker, IngestGate, Jitter, QueryEmbedCache, RetryPolicy,
};
use yuuzu_rag::sparse::{CjkSparseEmbedder, SparseVectorData, token_index};

fn base_env() -> HashMap<String, String> {
    HashMap::from([
        ("QDRANT_URL".to_owned(), "http://127.0.0.1:6334".to_owned()),
        (
            "LLM_BASE_URL".to_owned(),
            "https://api.example.com/v1".to_owned(),
        ),
        ("LLM_API_KEY".to_owned(), "sk-test".to_owned()),
        ("LLM_MODEL".to_owned(), "gpt-4o-mini".to_owned()),
        (
            "EMBEDDING_BASE_URL".to_owned(),
            "https://api.example.com/v1".to_owned(),
        ),
        ("EMBEDDING_API_KEY".to_owned(), "sk-test".to_owned()),
        (
            "EMBEDDING_MODEL".to_owned(),
            "text-embedding-3-small".to_owned(),
        ),
        ("EMBEDDING_DIM".to_owned(), "1536".to_owned()),
    ])
}

fn reference_sparse_embed(embedder: CjkSparseEmbedder, text: &str) -> SparseVectorData {
    let mut frequencies: BTreeMap<u32, u32> = BTreeMap::new();
    for token in embedder.tokenize(text) {
        *frequencies.entry(token_index(&token)).or_insert(0) += 1;
    }
    let (indices, values) = frequencies
        .into_iter()
        .map(|(index, tf)| (index, 1.0 + (tf as f32).ln()))
        .unzip();
    SparseVectorData { indices, values }
}

// ============================================================================
// Bug #2: CircuitBreaker HTTP 500 tripping + 4xx neutrality (never trips,
//         never resets consecutive failure streak).
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum SimOutcome {
    Ok,
    Status(u16),
    Transport,
    InvalidResponse,
}

fn outcome_strategy() -> impl Strategy<Value = SimOutcome> {
    prop_oneof![
        3 => Just(SimOutcome::Ok),
        3 => (400u16..429u16).prop_map(SimOutcome::Status),
        1 => Just(SimOutcome::Status(429)),
        3 => (500u16..512u16).prop_map(SimOutcome::Status),
        1 => Just(SimOutcome::Transport),
        1 => Just(SimOutcome::InvalidResponse),
    ]
}

fn to_error(outcome: SimOutcome) -> Result<(), AppError> {
    match outcome {
        SimOutcome::Ok => Ok(()),
        SimOutcome::Status(code) => Err(AppError::upstream_status("prop", code, "body")),
        SimOutcome::Transport => Err(AppError::UpstreamTransport {
            provider: "prop",
            message: "conn reset".to_owned(),
            timed_out: false,
        }),
        SimOutcome::InvalidResponse => Err(AppError::invalid_response("prop", "bad json")),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Bug #2: Sequential model check of CircuitBreaker over arbitrary HTTP
    /// status sequences, confirming HTTP 500 trips the breaker and 4xx (except
    /// 429) neither trips nor resets the streak.
    #[test]
    fn prop_bug2_circuit_breaker_500_trips_and_4xx_is_neutral(
        threshold in 1u32..=6,
        ops in prop::collection::vec(outcome_strategy(), 1..=35),
    ) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async move {
            let breaker = CircuitBreaker::new(
                "prop",
                NonZeroU32::new(threshold).unwrap(),
                Duration::from_secs(600),
            );
            let mut expected_failures = 0u32;
            let mut expected_open = false;

            for op in ops {
                let res = breaker.call(async { to_error(op) }).await;
                if expected_open {
                    let is_open = matches!(res, Err(AppError::CircuitOpen { .. }));
                    prop_assert!(is_open);
                    prop_assert_eq!(breaker.state(), BreakerState::Open);
                    continue;
                }
                match op {
                    SimOutcome::Ok => {
                        prop_assert!(res.is_ok());
                        expected_failures = 0;
                    }
                    SimOutcome::Status(code) if code != 429 && code < 500 => {
                        let err = res.unwrap_err();
                        prop_assert!(!err.is_circuit_failure());
                        prop_assert!(!err.is_transient());
                        // Neutral 4xx must NOT reset or increment failure streak.
                    }
                    other => {
                        let err = res.unwrap_err();
                        prop_assert!(err.is_circuit_failure());
                        if matches!(other, SimOutcome::Status(500)) {
                            prop_assert!(!err.is_transient());
                        }
                        expected_failures += 1;
                        if expected_failures >= threshold {
                            expected_open = true;
                        }
                    }
                }
                prop_assert_eq!(
                    breaker.state(),
                    if expected_open { BreakerState::Open } else { BreakerState::Closed }
                );
            }
            Ok(())
        })?;
    }

    // ========================================================================
    // Bug #5: IngestGate permit conservation & immediate 429 when saturated.
    // ========================================================================
    #[test]
    fn prop_bug5_ingest_gate_conserves_permits_and_rejects_when_full(
        capacity in 1usize..=12,
        actions in prop::collection::vec(any::<bool>(), 1..=60),
    ) {
        let gate = IngestGate::new(NonZeroUsize::new(capacity).unwrap());
        let mut held = Vec::new();
        for acquire in actions {
            if acquire {
                match gate.try_acquire() {
                    Ok(permit) => {
                        prop_assert!(held.len() < capacity);
                        held.push(permit);
                    }
                    Err(AppError::TooManyRequests { retry_after_secs }) => {
                        prop_assert_eq!(held.len(), capacity);
                        prop_assert!(retry_after_secs >= 1);
                    }
                    Err(other) => prop_assert!(false, "unexpected error: {:?}", other),
                }
            } else {
                held.pop();
            }
            prop_assert_eq!(gate.available() + held.len(), capacity);
        }
        drop(held);
        prop_assert_eq!(gate.available(), capacity);
    }

    // ========================================================================
    // Bug #7 & #8: Model-origin exclusion across ALL providers & single error
    //              prefix on DoclingOcrEngine.
    // ========================================================================
    #[test]
    fn prop_bug7_and_bug8_excluded_models_rejected_all_providers_no_double_prefix(
        marker_idx in 0usize..10,
        flip_mask in any::<u32>(),
        prefix in "[a-zA-Z0-9_./-]{0,12}",
        suffix in "[a-zA-Z0-9_./-]{0,12}",
        role in 0u8..4,
    ) {
        const MARKERS: [&str; 10] = [
            "bge", "baai", "gte", "qwen", "paddle",
            "rapidocr", "multilingual-e5", "multilinguale5", "intfloat", "deepseek",
        ];
        let raw_marker = MARKERS[marker_idx];
        let mixed: String = raw_marker
            .chars()
            .enumerate()
            .map(|(i, c)| {
                if ((flip_mask >> (i % 32)) & 1) == 1 {
                    c.to_ascii_uppercase()
                } else {
                    c
                }
            })
            .collect();
        let candidate = format!("{prefix}{mixed}{suffix}");

        let mut env = base_env();
        match role {
            0 => {
                env.insert("LLM_MODEL".to_owned(), candidate);
            }
            1 => {
                env.insert("EMBEDDING_MODEL".to_owned(), candidate);
            }
            2 => {
                env.insert("RERANKER_PROVIDER".to_owned(), "custom_api".to_owned());
                env.insert("RERANKER_BASE_URL".to_owned(), "https://rerank.example.com".to_owned());
                env.insert("RERANKER_MODEL".to_owned(), candidate);
            }
            _ => {
                env.insert("PARSER_PROVIDER".to_owned(), "docling_serve".to_owned());
                env.insert("DOCLING_SERVE_URL".to_owned(), "http://127.0.0.1:5001".to_owned());
                env.insert("DOCLING_OCR_ENGINE".to_owned(), candidate);
            }
        }
        let err = AppConfig::from_map(&env).expect_err("excluded origin must be rejected");
        let rendered = err.to_string();
        prop_assert!(
            rendered.contains("excluded by the model-origin policy"),
            "unexpected error: {}",
            rendered
        );
        // Bug #8: never double-prefix "invalid configuration:"
        prop_assert_eq!(
            rendered.matches("invalid configuration:").count(),
            1,
            "double prefix detected: {}",
            rendered
        );
    }

    // ========================================================================
    // Bug #10: Device resolution safety across all (ComputeDevice, DeviceProbe).
    // ========================================================================
    #[test]
    fn prop_bug10_device_resolution_matrix(
        req_idx in 0u8..4,
        local_models in any::<bool>(),
        cuda_compiled in any::<bool>(),
        cuda_detected in any::<bool>(),
        mps_compiled in any::<bool>(),
        mps_detected in any::<bool>(),
    ) {
        let req = match req_idx {
            0 => ComputeDevice::Auto,
            1 => ComputeDevice::Cpu,
            2 => ComputeDevice::Cuda,
            _ => ComputeDevice::Mps,
        };
        let probe = DeviceProbe {
            local_models,
            cuda_compiled,
            cuda_detected,
            mps_compiled,
            mps_detected,
        };
        let cuda_ok = local_models && cuda_compiled && cuda_detected;
        let mps_ok = local_models && mps_compiled && mps_detected;
        let res = resolve_device(req, &probe);
        match req {
            ComputeDevice::Cpu => prop_assert_eq!(res.unwrap(), ResolvedDevice::Cpu),
            ComputeDevice::Auto => {
                let resolved = res.unwrap();
                if cuda_ok {
                    prop_assert_eq!(resolved, ResolvedDevice::Cuda);
                } else if mps_ok {
                    prop_assert_eq!(resolved, ResolvedDevice::Mps);
                } else {
                    prop_assert_eq!(resolved, ResolvedDevice::Cpu);
                }
            }
            ComputeDevice::Cuda => {
                prop_assert_eq!(res.is_ok(), cuda_ok);
                if let Ok(d) = res {
                    prop_assert_eq!(d, ResolvedDevice::Cuda);
                }
            }
            ComputeDevice::Mps => {
                prop_assert_eq!(res.is_ok(), mps_ok);
                if let Ok(d) = res {
                    prop_assert_eq!(d, ResolvedDevice::Mps);
                }
            }
        }
    }

    // ========================================================================
    // Bug #11: CjkSparseEmbedder fast scanner == reference tokenize() bit-for-bit,
    //          sorted unique indices, finite log-TF >= 1.0, case-insensitive ASCII.
    // ========================================================================
    #[test]
    fn prop_bug11_sparse_fast_scanner_matches_reference_exact(
        parts in prop::collection::vec(
            prop_oneof![
                "[a-zA-Z0-9]{1,8}([-_/.][a-zA-Z0-9]{1,6}){0,3}",
                "第[0-9一二三四五六七八九十百千]{1,4}[條項款目章節]",
                "第[0-9]{1,3}個",
                "[保固退換貨條款發票流程測試料號規範あいうカタカナ한글]{1,12}",
                "[ ，。！？：；|/\\-_.\n\t]{1,4}",
            ],
            0..=20,
        )
    ) {
        let text = parts.concat();
        let embedder = CjkSparseEmbedder::new(SparseConfig::CjkNgram);
        let fast = embedder.embed(&text);
        let reference = reference_sparse_embed(embedder, &text);
        prop_assert_eq!(&fast, &reference, "mismatch on input: {:?}", text);
        prop_assert_eq!(fast.indices.len(), fast.values.len());
        prop_assert!(fast.indices.windows(2).all(|w| w[0] < w[1]));
        prop_assert!(fast.values.iter().all(|v| v.is_finite() && *v >= 1.0));
        // Deterministic & case-insensitive on ASCII
        prop_assert_eq!(embedder.embed(&text.to_ascii_uppercase()), embedder.embed(&text.to_ascii_lowercase()));
    }

    // ========================================================================
    // Bug #12: ThresholdFilter rejects IEEE-754 NaN for any finite threshold.
    // ========================================================================
    #[test]
    fn prop_bug12_threshold_filter_always_drops_nan(
        threshold in -1e6f32..1e6f32,
        scores in prop::collection::vec(
            prop_oneof![
                Just(f32::NAN),
                Just(f32::INFINITY),
                Just(f32::NEG_INFINITY),
                -1e6f32..1e6f32,
            ],
            0..=30,
        ),
    ) {
        let chunks: Vec<RetrievedChunk> = scores
            .iter()
            .enumerate()
            .map(|(i, &score)| RetrievedChunk {
                score,
                content: format!("c{i}"),
                metadata: ChunkMetadata {
                    chunk_id: Uuid::from_u128(i as u128 + 1),
                    kb_id: "kb".to_owned(),
                    doc_id: "doc".to_owned(),
                    filename: "f.md".to_owned(),
                    source_hash: "h".to_owned(),
                    acl_groups: vec!["g".to_owned()],
                    template_type: "general".to_owned(),
                    effective_date: None,
                    chunk_index: i as u32,
                    page_no: None,
                    headings: vec![],
                    bboxes: vec![],
                    enabled: true,
                },
            })
            .collect();
        let kept = filter_by_threshold(chunks, threshold);
        for item in &kept {
            prop_assert!(!item.score.is_nan());
            prop_assert!(item.score >= threshold);
        }
        let expected_count = scores.iter().filter(|s| !s.is_nan() && **s >= threshold).count();
        prop_assert_eq!(kept.len(), expected_count);
    }

    // ========================================================================
    // Bug #13: CitationExtractor dedup, ignores [0] & out-of-range, preserves
    //          first-appearance order and provenance fidelity.
    // ========================================================================
    #[test]
    fn prop_bug13_citations_unique_in_bounds_and_ordered(
        n in 0usize..=12,
        markers in prop::collection::vec(0u32..=30, 0..=25),
    ) {
        let chunks: Vec<RetrievedChunk> = (0..n)
            .map(|i| RetrievedChunk {
                score: 0.9 - (i as f32) * 0.01,
                content: format!("chunk {i}"),
                metadata: ChunkMetadata {
                    chunk_id: Uuid::from_u128(1000 + i as u128),
                    kb_id: format!("kb-{i}"),
                    doc_id: format!("doc-{i}"),
                    filename: format!("f-{i}.pdf"),
                    source_hash: "hash".to_owned(),
                    acl_groups: vec!["finance".to_owned()],
                    template_type: "sop".to_owned(),
                    effective_date: None,
                    chunk_index: i as u32,
                    page_no: Some((i + 1) as u32),
                    headings: vec![],
                    bboxes: vec![BBox {
                        page_no: (i + 1) as u32,
                        l: 1.0,
                        t: 10.0,
                        r: 20.0,
                        b: 2.0,
                        coord_origin: "BOTTOMLEFT".to_owned(),
                    }],
                    enabled: true,
                },
            })
            .collect();
        let answer: String = markers.iter().map(|m| format!("見[{m}]。")).collect();
        let citations = extract_citations(&answer, &chunks);

        let mut expected_order = Vec::new();
        let mut seen = BTreeSet::new();
        for m in markers {
            if m >= 1 && (m as usize) <= n && seen.insert(m) {
                expected_order.push(m);
            }
        }
        let actual_order: Vec<u32> = citations.iter().map(|c| c.index).collect();
        prop_assert_eq!(actual_order, expected_order);
        for c in &citations {
            let src = &chunks[(c.index - 1) as usize];
            prop_assert_eq!(c.chunk_id, src.metadata.chunk_id);
            prop_assert_eq!(c.page_no, src.metadata.page_no);
            prop_assert_eq!(&c.bboxes, &src.metadata.bboxes);
        }
    }

    // ========================================================================
    // Bug #14: RetrievalFilterSpec empty/whitespace access & normalization.
    // ========================================================================
    #[test]
    fn prop_bug14_empty_or_whitespace_acl_and_kb_scope(
        ws_groups in prop::collection::vec("[ \t\n\r]{0,5}", 0..=6),
        valid_groups in prop::collection::vec("[a-z]{1,6}", 1..=5),
        ws_kbs in prop::collection::vec("[ \t\n\r]{0,5}", 0..=6),
    ) {
        let spec_no_group = RetrievalFilterSpec::new(ws_groups.clone(), None);
        prop_assert!(spec_no_group.is_empty_access());

        let spec_empty_kb = RetrievalFilterSpec::new(valid_groups.clone(), Some(ws_kbs));
        prop_assert!(spec_empty_kb.is_empty_access());
        prop_assert!(!spec_empty_kb.kb_scope.is_restricted_non_empty());
        prop_assert_eq!(spec_empty_kb.kb_scope, KbScope::Restricted(vec![]));

        let norm = normalize_groups(&valid_groups);
        prop_assert_eq!(normalize_groups(&norm), norm.clone());
        prop_assert!(norm.windows(2).all(|w| w[0] < w[1]));
    }

    // ========================================================================
    // Bug #15: split_oversized never cuts inside Markdown table rows and
    //          respects max_chunk_chars on non-atomic units.
    // ========================================================================
    #[test]
    fn prop_bug15_split_oversized_preserves_table_rows_and_limits(
        max_chars in 24usize..=120,
        overlap_ratio in 0usize..=4,
        paragraphs in prop::collection::vec("[保固退換貨條款說明內容。]{10,80}", 1..=6),
        table_rows in prop::collection::vec("[A-Z0-9]{3,12}", 1..=8),
    ) {
        let overlap = (max_chars * overlap_ratio / 10).min(max_chars - 1);
        let mut rendered_rows = vec!["| Code | Note |".to_owned(), "| --- | --- |".to_owned()];
        for code in &table_rows {
            rendered_rows.push(format!("| {code} | 退換貨規則 |"));
        }
        let table_block = rendered_rows.join("\n");
        let mut blocks = paragraphs;
        blocks.insert(blocks.len() / 2, table_block);
        let full = blocks.join("\n\n");

        let pieces = split_oversized(
            vec![RawParsedChunk {
                text: full,
                page_no: Some(1),
                headings: vec!["H1".to_owned()],
                bboxes: vec![],
            }],
            max_chars,
            overlap,
        );
        prop_assert!(!pieces.is_empty());
        for piece in &pieces {
            prop_assert!(!piece.text.trim().is_empty());
            let mut has_table = false;
            for line in piece.text.lines() {
                if line.trim_start().starts_with('|') {
                    has_table = true;
                    prop_assert!(
                        rendered_rows.iter().any(|r| r == line.trim()),
                        "cut inside table row: {:?}",
                        line
                    );
                }
            }
            if !has_table {
                prop_assert!(
                    piece.text.chars().count() <= max_chars,
                    "non-table piece len {} > max {}: {:?}",
                    piece.text.chars().count(),
                    max_chars,
                    piece.text
                );
            }
        }
        for row in &rendered_rows[2..] {
            prop_assert!(
                pieces.iter().any(|p| p.text.lines().any(|l| l.trim() == row)),
                "lost table row: {}",
                row
            );
        }
    }

    // ========================================================================
    // Bug #16: O(1) QueryEmbedCache LRU capacity & eviction order exactness.
    // ========================================================================
    #[test]
    fn prop_bug16_query_embed_cache_matches_reference_lru(
        capacity in 1usize..=8,
        ops in prop::collection::vec((any::<bool>(), 0u8..12, -10.0f32..10.0f32), 1..=80),
    ) {
        let cache = QueryEmbedCache::new(capacity, Duration::from_secs(3600));
        // Simple reference LRU using VecDeque (front = MRU, back = LRU)
        let mut ref_order: VecDeque<String> = VecDeque::new();
        let mut ref_map: HashMap<String, Vec<f32>> = HashMap::new();

        for (is_insert, key_id, val) in ops {
            let key = format!("k{key_id}");
            if is_insert {
                let vec = vec![val, val + 1.0];
                cache.insert(key.clone(), vec.clone());
                if let Some(pos) = ref_order.iter().position(|k| k == &key) {
                    ref_order.remove(pos);
                } else if ref_order.len() >= capacity
                    && let Some(evicted) = ref_order.pop_back()
                {
                    ref_map.remove(&evicted);
                }
                ref_order.push_front(key.clone());
                ref_map.insert(key, vec);
            } else {
                let actual = cache.get(&key);
                let expected = ref_map.get(&key).cloned();
                if expected.is_some()
                    && let Some(pos) = ref_order.iter().position(|k| k == &key)
                {
                    ref_order.remove(pos);
                    ref_order.push_front(key);
                }
                prop_assert_eq!(actual, expected);
            }
            prop_assert_eq!(cache.len(), ref_map.len());
            prop_assert!(cache.len() <= capacity);
        }
    }

    // ========================================================================
    // Bug #17: RetryPolicy::backoff bounds & zero overflow across u32::MAX.
    // ========================================================================
    #[test]
    fn prop_bug17_retry_backoff_never_overflows_or_exceeds_max(
        base_ms in 0u64..=5_000,
        extra_ms in 0u64..=60_000,
        retry in any::<u32>(),
        unit in prop_oneof![-10.0f64..10.0f64, Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY)],
    ) {
        let max_ms = base_ms + extra_ms;
        let base = Duration::from_millis(base_ms);
        let max_d = Duration::from_millis(max_ms);
        let mut policy = RetryPolicy::new(5, base, max_d);
        policy.jitter = Jitter::None;
        let none_d = policy.backoff(retry, unit);
        prop_assert!(none_d <= max_d);
        prop_assert!(none_d >= base);

        policy.jitter = Jitter::Equal;
        let eq_d = policy.backoff(retry, if unit.is_nan() { 0.5 } else { unit });
        prop_assert!(eq_d <= none_d);
        prop_assert!(eq_d >= none_d / 2);
    }
}

// ============================================================================
// Exhaustive Unicode check for fast CjkSparseEmbedder vs regex tokenize()
// ============================================================================

#[test]
fn prop_bug11_sparse_cjk_script_matches_regex_for_every_unicode_scalar() {
    let embedder = CjkSparseEmbedder::new(SparseConfig::CjkNgram);
    for cp in 0u32..=0x10FFFF {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let mut buf = [0u8; 4];
        let s = c.encode_utf8(&mut buf);
        let fast = embedder.embed(s);
        let reference = reference_sparse_embed(embedder, s);
        assert_eq!(
            fast, reference,
            "Unicode mismatch at U+{cp:04X} ({c:?}): fast={fast:?} ref={reference:?}"
        );
    }
}

// ============================================================================
// Bug #3 & #4 & #9: Networked HTTP property regressions (non-finite Inf/NaN
// rejection before cache, query-string URL preservation, Docling ocr_preset).
// ============================================================================

async fn spawn_one_shot_http(
    status: u16,
    body: String,
) -> (Url, tokio::sync::oneshot::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break buf.len();
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let cl: usize = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buf.len() < header_end + cl {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let _ = tx.send(String::from_utf8_lossy(&buf).into_owned());
            let resp = format!(
                "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    (Url::parse(&format!("http://{addr}")).unwrap(), rx)
}

async fn spawn_sequence_http(
    responses: Vec<(u16, String)>,
) -> (Url, Arc<tokio::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let rec = Arc::clone(&recorded);
    tokio::spawn(async move {
        for (status, body) in responses {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break buf.len();
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let cl: usize = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buf.len() < header_end + cl {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            rec.lock()
                .await
                .push(String::from_utf8_lossy(&buf).into_owned());
            let resp = format!(
                "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    (Url::parse(&format!("http://{addr}")).unwrap(), recorded)
}

#[tokio::test]
async fn prop_bug3_non_finite_embedding_rejected_and_never_cached() {
    for bad_coord in ["1e39", "-1e39", "1e308"] {
        for dim in [1usize, 4, 8] {
            let mut bad_elems = vec!["0.25"; dim];
            bad_elems[dim - 1] = bad_coord;
            let bad_payload = format!(
                r#"{{"data":[{{"index":0,"embedding":[{}]}}]}}"#,
                bad_elems.join(",")
            );
            let good_elems = vec!["0.5"; dim];
            let good_payload = format!(
                r#"{{"data":[{{"index":0,"embedding":[{}]}}]}}"#,
                good_elems.join(",")
            );
            let (url, recorded) =
                spawn_sequence_http(vec![(200, bad_payload), (200, good_payload)]).await;
            let cfg = OpenAiEmbeddingConfig {
                base_url: url.join("/v1").unwrap(),
                api_key: Some("k".to_owned().into()),
                model: NonEmptyString::new("text-embedding-3-small").unwrap(),
                dim: NonZeroUsize::new(dim).unwrap(),
                batch_size: NonZeroUsize::new(8).unwrap(),
                connect_timeout: Duration::from_secs(2),
                timeout: Duration::from_secs(5),
                send_dimensions: false,
                custom_provider: false,
                extra_headers: Default::default(),
            };
            let res = ResilienceConfig {
                circuit_breaker_failure_threshold: NonZeroU32::new(5).unwrap(),
                circuit_breaker_cooldown: Duration::from_secs(30),
                http_max_retries: 0,
                http_retry_base_delay: Duration::from_millis(1),
                http_retry_max_delay: Duration::from_millis(5),
            };
            let inner = Arc::new(OpenAiDenseEmbedder::new(&cfg, &res).unwrap());
            let cache = QueryEmbedCache::new(16, Duration::from_secs(60));
            let cached = CachedDenseEmbedder::new(inner, cache);
            let err = cached
                .embed_query("test query")
                .await
                .expect_err("non-finite embedding must fail");
            assert!(
                matches!(err, AppError::UpstreamInvalidResponse { .. }),
                "expected UpstreamInvalidResponse, got {err:?}"
            );
            assert_eq!(err.status().as_u16(), 502);
            // Prove the rejected vector was NOT cached: a second call for the
            // same query hits upstream again and returns the valid vector.
            let second = cached
                .embed_query("test query")
                .await
                .expect("second call must bypass cache and succeed");
            assert_eq!(second, vec![0.5f32; dim]);
            assert_eq!(
                recorded.lock().await.len(),
                2,
                "rejected non-finite vector must never be cached"
            );
        }
    }
}

#[tokio::test]
async fn prop_bug4_endpoint_preserves_query_string_and_trims_slashes() {
    let cases = [
        (
            "/v1?api-version=2024-06-01",
            "/v1/embeddings?api-version=2024-06-01",
        ),
        (
            "/v1/?api-version=2024-06-01",
            "/v1/embeddings?api-version=2024-06-01",
        ),
        (
            "/v1/embeddings?api-version=2024-06-01",
            "/v1/embeddings?api-version=2024-06-01",
        ),
        (
            "/v1/embeddings/?api-version=2024-06-01&foo=bar",
            "/v1/embeddings?api-version=2024-06-01&foo=bar",
        ),
    ];
    for (input_path, expected_req_target) in cases {
        let payload = r#"{"data":[{"index":0,"embedding":[0.5,0.5]}]}"#.to_owned();
        let (base, rx) = spawn_one_shot_http(200, payload).await;
        let url = Url::parse(&format!("{base}{}", input_path.trim_start_matches('/'))).unwrap();
        let cfg = OpenAiEmbeddingConfig {
            base_url: url,
            api_key: Some("k".to_owned().into()),
            model: NonEmptyString::new("text-embedding-3-small").unwrap(),
            dim: NonZeroUsize::new(2).unwrap(),
            batch_size: NonZeroUsize::new(8).unwrap(),
            connect_timeout: Duration::from_secs(2),
            timeout: Duration::from_secs(5),
            send_dimensions: false,
            custom_provider: false,
            extra_headers: Default::default(),
        };
        let res = ResilienceConfig {
            circuit_breaker_failure_threshold: NonZeroU32::new(5).unwrap(),
            circuit_breaker_cooldown: Duration::from_secs(30),
            http_max_retries: 0,
            http_retry_base_delay: Duration::from_millis(1),
            http_retry_max_delay: Duration::from_millis(5),
        };
        let embedder = OpenAiDenseEmbedder::new(&cfg, &res).unwrap();
        let out = embedder.embed_query("hi").await.unwrap();
        assert_eq!(out, vec![0.5, 0.5]);
        let raw_req = rx.await.unwrap();
        let request_line = raw_req.lines().next().unwrap();
        assert_eq!(
            request_line,
            format!("POST {expected_req_target} HTTP/1.1"),
            "query string corrupted for {input_path}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Bug #4 (randomized): arbitrary path segments, trailing slashes, and
    /// query strings preserve query verbatim and never double-append `/embeddings`.
    #[test]
    fn prop_bug4_random_base_urls_preserve_query_and_suffix(
        prefix in prop::collection::vec("[a-z0-9]{1,6}", 0..=3),
        already_has_suffix in any::<bool>(),
        trailing_slashes in 0usize..=3,
        qkey in "[a-z]{1,8}",
        qval in "[a-z0-9_-]{1,12}",
    ) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async move {
            let payload = r#"{"data":[{"index":0,"embedding":[1.0]}]}"#.to_owned();
            let (base, rx) = spawn_one_shot_http(200, payload).await;
            let mut path = if prefix.is_empty() {
                String::new()
            } else {
                format!("/{}", prefix.join("/"))
            };
            if already_has_suffix {
                path.push_str("/embeddings");
            }
            let expected_path = if already_has_suffix {
                path.clone()
            } else {
                format!("{path}/embeddings")
            };
            for _ in 0..trailing_slashes {
                path.push('/');
            }
            let query = format!("{qkey}={qval}");
            let mut url = base;
            url.set_path(&path);
            url.set_query(Some(&query));

            let cfg = OpenAiEmbeddingConfig {
                base_url: url,
                api_key: Some("k".to_owned().into()),
                model: NonEmptyString::new("text-embedding-3-small").unwrap(),
                dim: NonZeroUsize::new(1).unwrap(),
                batch_size: NonZeroUsize::new(8).unwrap(),
                connect_timeout: Duration::from_secs(2),
                timeout: Duration::from_secs(5),
                send_dimensions: false,
                custom_provider: false,
                extra_headers: Default::default(),
            };
            let res = ResilienceConfig {
                circuit_breaker_failure_threshold: NonZeroU32::new(5).unwrap(),
                circuit_breaker_cooldown: Duration::from_secs(30),
                http_max_retries: 0,
                http_retry_base_delay: Duration::from_millis(1),
                http_retry_max_delay: Duration::from_millis(5),
            };
            let embedder = OpenAiDenseEmbedder::new(&cfg, &res).unwrap();
            let out = embedder.embed_query("q").await.unwrap();
            prop_assert_eq!(out, vec![1.0]);
            let raw_req = rx.await.unwrap();
            let req_line = raw_req.lines().next().unwrap();
            prop_assert_eq!(req_line, format!("POST {expected_path}?{query} HTTP/1.1"));
            Ok(())
        })?;
    }

    /// Bug #6 (F5 config boundary): non-positive EMBEDDING_DIM and invalid
    /// chunk overlap >= max_chunk_chars are always rejected at startup.
    #[test]
    fn prop_bug6_config_rejects_invalid_dim_and_chunk_overlap(
        bad_dim in -1000i64..=0,
        max_chars in 1usize..=2000,
        extra_overlap in 0usize..=500,
    ) {
        let mut env = base_env();
        env.insert("EMBEDDING_DIM".to_owned(), bad_dim.to_string());
        let dim_err = AppConfig::from_map(&env).is_err();
        prop_assert!(dim_err);

        let mut env2 = base_env();
        env2.insert("PARSER_MAX_CHUNK_CHARS".to_owned(), max_chars.to_string());
        env2.insert(
            "PARSER_CHUNK_OVERLAP_CHARS".to_owned(),
            (max_chars + extra_overlap).to_string(),
        );
        let ov_err = AppConfig::from_map(&env2).is_err();
        prop_assert!(ov_err);
    }

    /// CE-5: `doc_id_for` never collides across distinct `(kb_id, filename)`
    /// tuples even when both contain `:`, `\0`, or CJK characters, and Replace
    /// never collides with Versioned.
    #[test]
    fn prop_ce5_doc_id_for_injective_with_colons_and_unicode(
        kb1 in "[a-z0-9:_\0保固]{1,12}",
        file1 in "[a-z0-9:._\0退換貨]{1,16}",
        kb2 in "[a-z0-9:_\0保固]{1,12}",
        file2 in "[a-z0-9:._\0退換貨]{1,16}",
        hash in "[0-9a-f]{16,64}",
    ) {
        prop_assume!((&kb1, &file1) != (&kb2, &file2));
        let d1 = doc_id_for(&kb1, &file1, &hash, DocIdMode::Replace);
        let d2 = doc_id_for(&kb2, &file2, &hash, DocIdMode::Replace);
        prop_assert_ne!(d1, d2);
        let v1 = doc_id_for(
            &kb1,
            &file1,
            &hash,
            DocIdMode::Versioned {
                upload_id: Uuid::from_u128(42),
            },
        );
        prop_assert_ne!(d1, v1);
    }
}

#[tokio::test]
async fn prop_bug9_docling_always_sends_matching_ocr_engine_and_preset() {
    let ok_json = serde_json::json!({
        "document": {"json_content": {"body": {"children": []}, "texts": [], "tables": [], "groups": [], "pictures": []}},
        "status": "success",
        "errors": []
    })
    .to_string();
    for engine in [
        DoclingOcrEngine::Tesseract,
        DoclingOcrEngine::TesseractBest,
        DoclingOcrEngine::TesserOcr,
        DoclingOcrEngine::EasyOcr,
        DoclingOcrEngine::NemotronParse,
        DoclingOcrEngine::NdlOcrLite,
        DoclingOcrEngine::OcrMac,
    ] {
        for mode in [DoclingTableMode::Fast, DoclingTableMode::Accurate] {
            let (url, rx) = spawn_one_shot_http(200, ok_json.clone()).await;
            let cfg = DoclingServeConfig {
                base_url: url,
                api_key: None,
                connect_timeout: Duration::from_secs(2),
                timeout: Duration::from_secs(5),
                do_ocr: true,
                ocr_engine: engine,
                ocr_lang: vec!["chi_tra".to_owned(), "eng".to_owned()],
                do_table_structure: true,
                table_mode: mode,
                images_scale: None,
                hybrid_min_conf: None,
                page_batch_size: 12,
                vlm_api: None,
                max_chunk_chars: 1200,
                chunk_overlap_chars: 150,
            };
            let res = ResilienceConfig {
                circuit_breaker_failure_threshold: NonZeroU32::new(5).unwrap(),
                circuit_breaker_cooldown: Duration::from_secs(30),
                http_max_retries: 0,
                http_retry_base_delay: Duration::from_millis(1),
                http_retry_max_delay: Duration::from_millis(5),
            };
            let parser = DoclingServeParser::new(&cfg, &res).unwrap();
            let _ = parser.parse("scan.png", b"fake-png").await.unwrap();
            let raw_req = rx.await.unwrap();
            let expected = engine.as_str();
            assert!(
                raw_req.contains(&format!("name=\"ocr_engine\"\r\n\r\n{expected}")),
                "missing ocr_engine={expected}"
            );
            assert!(
                raw_req.contains(&format!("name=\"ocr_preset\"\r\n\r\n{expected}")),
                "missing ocr_preset={expected}"
            );
            assert!(!raw_req.contains("rapidocr"));
            assert!(!raw_req.contains("name=\"ocr_preset\"\r\n\r\nauto"));
        }
    }
}
