use std::hint::black_box;
use std::time::{Duration, Instant};

use yuuzu_rag::config::SparseConfig;
use yuuzu_rag::resilience::QueryEmbedCache;
use yuuzu_rag::sparse::CjkSparseEmbedder;

const SAMPLE_CHUNKS: &[&str] = &[
    "[章節: 第14條 退換貨規範]\n依表單編號 RMA-2026 及型號 ISO-9001/B.2，採購退換貨作業須於收到貨品三十日內檢附原始統一發票辦理，料號 SKU-0042-ALPHA 適用專案條款第14條與第28款。",
    "[章節: 人資請假辦法 > 第三章 特休]\n員工滿一年享有特休七日，請假須提前三日於 EIP-HR/2026 系統提出申請並經直屬主管核准，逾期依第3條第2項辦理。",
    "[章節: 資訊安全政策]\n禁止於未授權外部模型上傳機密資料，所有 API 請求須通過 TLS-1.3 與 OAuth2.0/PKCE 驗證，違者依資安管理辦法第102條懲處。",
    "| 料號代碼 | 退貨天數 | 適用部門 | 備註 |\n| --- | --- | --- |\n| SKU-0001-ALPHA | 30天 | 財務部 | 需附原發票 |\n| SKU-0002-BETA | 14天 | 採購部 | 拆封不退 |",
];

fn bench_ms<F: FnMut()>(name: &str, warmup: usize, runs: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        for _ in 0..iters {
            f();
        }
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let min = samples[0];
    let max = samples[samples.len() - 1];
    let per_iter_us = (median * 1000.0) / (iters as f64);
    println!(
        "{name}: median={median:.3} ms (min={min:.3}, max={max:.3}, runs={runs}, iters={iters}, per_iter={per_iter_us:.3} us)"
    );
}

fn main() {
    let embedder = CjkSparseEmbedder::new(SparseConfig::CjkNgram);
    let mut work_sink = 0usize;

    // 1. Sparse embed: 500 realistic CJK+clause+code chunks (batch ingest workload)
    let corpus: Vec<String> = (0..500)
        .map(|i| format!("{} (doc #{i})", SAMPLE_CHUNKS[i % SAMPLE_CHUNKS.len()]))
        .collect();
    bench_ms("sparse_ngram_500_chunks", 2, 9, 1, || {
        let mut total = 0usize;
        for text in &corpus {
            let v = embedder.embed(black_box(text));
            total += v.indices.len();
        }
        work_sink ^= black_box(total);
    });

    // 2. Sparse embed: single short query (search hot path)
    let query = "依 RMA-2026 第14條 退換貨期限與發票規定";
    bench_ms("sparse_ngram_single_query_x10k", 2, 9, 10_000, || {
        let v = embedder.embed(black_box(query));
        work_sink ^= black_box(v.indices.len());
    });

    // 3. QueryEmbedCache hit throughput (100k hits on 768-dim vectors)
    let cache = QueryEmbedCache::new(256, Duration::from_secs(300));
    for i in 0..128 {
        cache.insert(format!("query-{i}"), vec![0.125f32; 768]);
    }
    bench_ms("query_embed_cache_hit_768d_x10k", 2, 9, 10_000, || {
        let hit = cache.get(black_box("query-42"));
        work_sink ^= black_box(hit.map_or(0, |v| v.len()));
    });

    println!("work_checksum={work_sink}");
}
