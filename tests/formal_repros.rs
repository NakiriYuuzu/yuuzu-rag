//! Live regression tests for all 6 formal counterexamples (CE-1 through CE-6)
//! discovered by TLC and Z3 in `.agents/skills/formal-invariants/`.
//!
//! Every test runs by default in `cargo test` (against Qdrant at
//! `QDRANT_TEST_URL`, default `http://127.0.0.1:6334`, dropping its temporary
//! collection afterwards).

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::routing::post;
use axum::{Json, Router};
use qdrant_client::Qdrant;
use serde_json::{Value, json};
use tokio::sync::Notify;
use uuid::Uuid;

use yuuzu_rag::config::AppConfig;
use yuuzu_rag::domain::{
    AclGroups, ChunkMetadata, ChunkRecord, NonEmptyString, RetrievalFilterSpec, RetrievalRequest,
};
use yuuzu_rag::engine::{IngestRequest, RagEngine};
use yuuzu_rag::error::AppError;
use yuuzu_rag::parser::{DocIdMode, doc_id_for, sha256_hex};
use yuuzu_rag::resilience::{BreakerState, CircuitBreaker};
use yuuzu_rag::sparse::SparseVectorData;

fn qdrant_url() -> String {
    std::env::var("QDRANT_TEST_URL")
        .or_else(|_| std::env::var("TEST_QDRANT_URL"))
        .unwrap_or_else(|_| "http://127.0.0.1:6334".to_owned())
}

async fn drop_collection(name: &str) {
    if let Ok(client) = Qdrant::from_url(&qdrant_url())
        .skip_compatibility_check()
        .build()
        && client.collection_exists(name).await.unwrap_or(false)
    {
        let _ = client.delete_collection(name).await;
    }
}

/// CE-1 (`CircuitBreaker::OpenRespectsCooldown`):
/// A stale caller admitted while Closed that completes Ok after the breaker
/// tripped Open must NOT overwrite Open back to Closed before cooldown elapses.
#[tokio::test]
async fn ce1_stale_closed_ok_never_closes_open_breaker_before_cooldown() {
    let breaker = Arc::new(CircuitBreaker::new(
        "test",
        NonZeroU32::new(2).unwrap(),
        Duration::from_secs(60),
    ));
    let c1_entered = Arc::new(Notify::new());
    let c1_release = Arc::new(Notify::new());

    let b1 = Arc::clone(&breaker);
    let entered = Arc::clone(&c1_entered);
    let release = Arc::clone(&c1_release);
    let c1 = tokio::spawn(async move {
        b1.call(async move {
            entered.notify_one();
            release.notified().await;
            Ok::<_, AppError>(())
        })
        .await
    });
    c1_entered.notified().await;

    for _ in 0..2 {
        let _ = breaker
            .call(async { Err::<(), _>(AppError::upstream_status("test", 500, "err")) })
            .await;
    }
    assert_eq!(breaker.state(), BreakerState::Open);

    c1_release.notify_one();
    assert!(c1.await.unwrap().is_ok());
    assert_eq!(
        breaker.state(),
        BreakerState::Open,
        "stale Closed Ok must not close an Open breaker before cooldown"
    );
}

/// CE-2 (`CircuitBreaker::AtMostOneHalfOpenProbe`, `NoForeignProbeReset`, `ProbeFlagConsistent`):
/// Neither a stale Closed 4xx error nor a cancelled stale Closed future may
/// clear an active HalfOpen probe's slot; cancelling the genuine probe itself
/// MUST release the slot so no deadlock occurs.
#[tokio::test]
async fn ce2_stale_closed_4xx_or_cancel_never_admits_second_half_open_probe() {
    let breaker = Arc::new(CircuitBreaker::new(
        "test",
        NonZeroU32::new(2).unwrap(),
        Duration::from_millis(30),
    ));
    let c1_entered = Arc::new(Notify::new());
    let c1_release = Arc::new(Notify::new());
    let c2_entered = Arc::new(Notify::new());

    let b1 = Arc::clone(&breaker);
    let e1 = Arc::clone(&c1_entered);
    let r1 = Arc::clone(&c1_release);
    let c1 = tokio::spawn(async move {
        b1.call(async move {
            e1.notify_one();
            r1.notified().await;
            Err::<(), _>(AppError::upstream_status("test", 400, "bad request"))
        })
        .await
    });
    let b2 = Arc::clone(&breaker);
    let e2 = Arc::clone(&c2_entered);
    let c2 = tokio::spawn(async move {
        b2.call(async move {
            e2.notify_one();
            std::future::pending::<Result<(), AppError>>().await
        })
        .await
    });
    c1_entered.notified().await;
    c2_entered.notified().await;

    for _ in 0..2 {
        let _ = breaker
            .call(async { Err::<(), _>(AppError::upstream_status("test", 500, "err")) })
            .await;
    }
    assert_eq!(breaker.state(), BreakerState::Open);

    tokio::time::sleep(Duration::from_millis(45)).await;
    assert_eq!(breaker.state(), BreakerState::HalfOpen);

    let active_probes = Arc::new(AtomicUsize::new(0));
    let max_concurrent_probes = Arc::new(AtomicUsize::new(0));
    let p1_entered = Arc::new(Notify::new());
    let p1_release = Arc::new(Notify::new());

    let bp1 = Arc::clone(&breaker);
    let ap1 = Arc::clone(&active_probes);
    let mp1 = Arc::clone(&max_concurrent_probes);
    let p1e = Arc::clone(&p1_entered);
    let p1r = Arc::clone(&p1_release);
    let p1 = tokio::spawn(async move {
        bp1.call(async move {
            let cur = ap1.fetch_add(1, Ordering::SeqCst) + 1;
            mp1.fetch_max(cur, Ordering::SeqCst);
            p1e.notify_one();
            p1r.notified().await;
            ap1.fetch_sub(1, Ordering::SeqCst);
            Ok::<_, AppError>(())
        })
        .await
    });
    p1_entered.notified().await;

    // Stale Closed caller returns 400 AND another stale Closed caller is aborted.
    c1_release.notify_one();
    assert!(c1.await.unwrap().is_err());
    c2.abort();
    let _ = c2.await;

    // A second HalfOpen probe MUST still be rejected while p1 is in flight.
    let second = breaker.call(async { Ok::<_, AppError>(()) }).await;
    assert!(
        matches!(second, Err(AppError::CircuitOpen { .. })),
        "expected CircuitOpen while genuine probe is in flight, got {second:?}"
    );
    assert_eq!(max_concurrent_probes.load(Ordering::SeqCst), 1);

    // Genuine probe succeeds -> breaker cleanly closes.
    p1_release.notify_one();
    assert!(p1.await.unwrap().is_ok());
    assert_eq!(breaker.state(), BreakerState::Closed);

    // Also verify genuine HalfOpen probe cancellation releases the slot (no deadlock).
    for _ in 0..2 {
        let _ = breaker
            .call(async { Err::<(), _>(AppError::upstream_status("test", 500, "err")) })
            .await;
    }
    tokio::time::sleep(Duration::from_millis(45)).await;
    let p_cancel_entered = Arc::new(Notify::new());
    let pce = Arc::clone(&p_cancel_entered);
    let b_cancel = Arc::clone(&breaker);
    let p_cancel = tokio::spawn(async move {
        b_cancel
            .call(async move {
                pce.notify_one();
                std::future::pending::<Result<(), AppError>>().await
            })
            .await
    });
    p_cancel_entered.notified().await;
    p_cancel.abort();
    let _ = p_cancel.await;
    // Next probe MUST be admitted and close the breaker.
    assert!(breaker.call(async { Ok::<_, AppError>(()) }).await.is_ok());
    assert_eq!(breaker.state(), BreakerState::Closed);
}

async fn spawn_delay_embed_mock(delay: Duration) -> String {
    async fn embeddings(
        axum::extract::State(delay): axum::extract::State<Duration>,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let inputs = body["input"].as_array().expect("input array");
        let data: Vec<Value> = (0..inputs.len())
            .map(|i| json!({"index": i, "embedding": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}))
            .collect();
        Json(json!({"data": data}))
    }
    let app = Router::new()
        .route("/v1/embeddings", post(embeddings))
        .with_state(delay);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}/v1")
}

fn test_engine_config(collection: &str, provider_base: &str) -> AppConfig {
    let env = HashMap::from([
        ("QDRANT_URL".to_owned(), qdrant_url()),
        ("QDRANT_COLLECTION".to_owned(), collection.to_owned()),
        ("LLM_BASE_URL".to_owned(), provider_base.to_owned()),
        ("LLM_API_KEY".to_owned(), "k".to_owned()),
        ("LLM_MODEL".to_owned(), "gpt-4o-mini".to_owned()),
        ("EMBEDDING_BASE_URL".to_owned(), provider_base.to_owned()),
        ("EMBEDDING_API_KEY".to_owned(), "k".to_owned()),
        (
            "EMBEDDING_MODEL".to_owned(),
            "text-embedding-3-small".to_owned(),
        ),
        ("EMBEDDING_DIM".to_owned(), "8".to_owned()),
        ("RERANKER_PROVIDER".to_owned(), "none".to_owned()),
        ("HTTP_MAX_RETRIES".to_owned(), "0".to_owned()),
    ]);
    AppConfig::from_map(&env).unwrap()
}

/// CE-3 (`DocumentLifecycle::NoUnlockedDeleteMidIngest`):
/// Concurrent `delete_document(doc_id)` against a document currently being
/// ingested MUST serialize on the level-1 `doc_lock` so either all chunks are
/// deleted cleanly after ingest or none are partially wiped mid-ingest.
#[tokio::test]
async fn ce3_delete_document_serializes_with_concurrent_ingest() {
    let collection = format!("yuuzu_ce3_{}", Uuid::new_v4().simple());
    let base = spawn_delay_embed_mock(Duration::from_millis(400)).await;
    let engine = Arc::new(
        RagEngine::new(test_engine_config(&collection, &base))
            .await
            .expect("connect Qdrant for CE-3"),
    );

    let bytes = b"# Policy\n\nSection one.\n\n# Section two\n\nDetails here.\n".to_vec();
    let expected_doc_id =
        doc_id_for("kb-ce3", "doc.md", &sha256_hex(&bytes), DocIdMode::Replace).to_string();

    let e_in = Arc::clone(&engine);
    let e_del = Arc::clone(&engine);
    let del_id = expected_doc_id.clone();

    let (ingested, deleted) = tokio::join!(
        e_in.ingest_document(IngestRequest {
            kb_id: "kb-ce3".to_owned(),
            filename: "doc.md".to_owned(),
            bytes,
            acl_groups: AclGroups::new(["hr"]).unwrap(),
            template_type: None,
            effective_date: None,
            replace_existing: true,
        }),
        async move {
            // Arrive while ingest is inside `embed_chunks` (holding `doc_lock` + `file_lock`).
            tokio::time::sleep(Duration::from_millis(120)).await;
            e_del.delete_document(&del_id).await
        }
    );
    let ingested = ingested.expect("ingest succeeds");
    let deleted = deleted.expect("delete succeeds");
    assert_eq!(ingested.doc_id, expected_doc_id);
    assert_eq!(ingested.chunk_count, 2);
    assert_eq!(
        deleted.deleted_chunks, 2,
        "delete must wait for ingest via doc_lock and delete ALL chunks (no mid-ingest partial wipe)"
    );
    let (remaining, _) = engine
        .store()
        .list_chunks("kb-ce3", None, 50, 0)
        .await
        .unwrap();
    assert!(remaining.is_empty());

    drop_collection(&collection).await;
}

/// CE-4 (`DocumentLifecycle::NoTornDocumentAfterFailedIngest`):
/// Multi-batch ingest (> UPSERT_BATCH = 128 chunks) stages new chunks with
/// `enabled=false` and atomically publishes `enabled=true` only after every
/// batch succeeds. If a multi-batch document fails mid-write, staged chunks are
/// invisible to `hybrid_search` even before rollback, and completely removed
/// after rollback.
#[tokio::test]
async fn ce4_multi_batch_staging_and_rollback_prevent_visible_torn_docs() {
    let collection = format!("yuuzu_ce4_{}", Uuid::new_v4().simple());
    let base = spawn_delay_embed_mock(Duration::ZERO).await;
    let engine = RagEngine::new(test_engine_config(&collection, &base))
        .await
        .expect("connect Qdrant for CE-4");

    // 1. Multi-batch (> 128) happy path: all 140 chunks staged disabled, then flipped enabled=true.
    let mut md = String::new();
    for i in 0..140 {
        md.push_str(&format!(
            "# Clause {i}\n\nPolicy text chunk number {i}.\n\n"
        ));
    }
    let up = engine
        .ingest_document(IngestRequest {
            kb_id: "kb-ce4".to_owned(),
            filename: "multi.md".to_owned(),
            bytes: md.into_bytes(),
            acl_groups: AclGroups::new(["hr"]).unwrap(),
            template_type: None,
            effective_date: None,
            replace_existing: true,
        })
        .await
        .expect("140-chunk multi-batch ingest succeeds");
    assert_eq!(up.chunk_count, 140);
    let (listed, _) = engine
        .store()
        .list_chunks("kb-ce4", Some(&up.doc_id), 200, 0)
        .await
        .unwrap();
    assert_eq!(listed.len(), 140);
    assert!(
        listed.iter().all(|c| c.metadata.enabled),
        "all 140 staged chunks must be published enabled=true"
    );

    // 2. Simulated partial multi-batch failure (staged batch 1 written disabled, batch 2 fails):
    //    Even BEFORE rollback, `hybrid_search` must see ZERO chunks of the partial doc;
    //    after compensating `delete_document`, ZERO points remain.
    let partial_doc = Uuid::new_v4().to_string();
    let staged_chunk = ChunkRecord {
        content: "partial staged v2 chunk".to_owned(),
        metadata: ChunkMetadata {
            chunk_id: Uuid::new_v4(),
            kb_id: "kb-ce4-partial".to_owned(),
            doc_id: partial_doc.clone(),
            filename: "partial.md".to_owned(),
            source_hash: "h".to_owned(),
            acl_groups: vec!["hr".to_owned()],
            template_type: "general".to_owned(),
            effective_date: None,
            chunk_index: 0,
            page_no: None,
            headings: vec![],
            bboxes: vec![],
            enabled: false,
        },
    };
    engine
        .store()
        .upsert_chunks(&[(
            staged_chunk,
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            SparseVectorData::default(),
        )])
        .await
        .unwrap();
    let spec = RetrievalFilterSpec::new(
        vec!["hr".to_owned()],
        Some(vec!["kb-ce4-partial".to_owned()]),
    );
    let visible = engine
        .store()
        .hybrid_search(
            &spec,
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &SparseVectorData::default(),
            10,
        )
        .await
        .unwrap();
    assert!(
        visible.is_empty(),
        "staged disabled batch must never be visible to readers before publish"
    );
    let rolled_back = engine.store().delete_document(&partial_doc).await.unwrap();
    assert_eq!(rolled_back, 1);
    assert!(!engine.store().document_exists(&partial_doc).await.unwrap());

    drop_collection(&collection).await;
}

/// CE-5 (`DocIdCrossKbInjectivity`):
/// Length-prefixed `doc_id_for` prevents cross-KB collisions even when `kb_id`
/// or `filename` contains `:`.
#[test]
fn ce5_doc_id_for_is_cross_kb_injective_even_with_colons() {
    let hash = sha256_hex(b"same enterprise policy document bytes");
    let doc_a = doc_id_for("hr", "2026:policy.pdf", &hash, DocIdMode::Replace);
    let doc_b = doc_id_for("hr:2026", "policy.pdf", &hash, DocIdMode::Replace);
    assert_ne!(
        doc_a, doc_b,
        "distinct (kb_id, filename) pairs across KBs must never collide"
    );
    let versioned = doc_id_for(
        "hr",
        "2026:policy.pdf",
        &hash,
        DocIdMode::Versioned {
            upload_id: Uuid::from_u128(1),
        },
    );
    assert_ne!(doc_a, versioned);
}

/// CE-6 (`EmptyUserGroupsNeverSuggestsExpandKb`):
/// Calling `RagEngine::retrieve()` with blank `user_groups` and restricted
/// `kb_ids` returns `total_hits == 0` AND `suggest_expand_kb == false`.
#[tokio::test]
async fn ce6_empty_user_groups_never_sets_suggest_expand_kb() {
    let collection = format!("yuuzu_ce6_{}", Uuid::new_v4().simple());
    let engine = RagEngine::new(test_engine_config(&collection, "http://127.0.0.1:1/v1"))
        .await
        .expect("connect Qdrant for CE-6");
    let resp = engine
        .retrieve(&RetrievalRequest {
            query: NonEmptyString::new("退換貨").unwrap(),
            user_groups: vec!["   ".to_owned()],
            kb_ids: Some(vec!["kb-a".to_owned()]),
            top_k: Some(5),
            score_threshold: None,
            candidate_k: None,
        })
        .await
        .expect("empty-access short-circuit does not call embedder");
    assert_eq!(resp.total_hits, 0);
    assert!(
        !resp.suggest_expand_kb,
        "empty user_groups must never suggest expanding KBs"
    );

    drop_collection(&collection).await;
}
