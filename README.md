# yuuzu-rag

yuuzu-rag 是企業多知識庫 RAG 後端，以單一 Rust 執行檔搭配單節點 Qdrant 運作。它負責文件解析與切塊、頁碼與座標溯源、以 `kb_id` 做邏輯多租戶、檢索前 ACL 過濾、中英文混合檢索（dense 加 CJK sparse，以 RRF 融合）、重排與附引用的問答。預設建置不含 Python、PyTorch 或 ONNX Runtime，LLM、Embedding 與 Reranker 都走外部 HTTP API。

完整規格見 [SPEC.md](SPEC.md)。

## 快速開始

### 本機 cargo run

本機建置與執行需要 Rust 1.88 以上與 Docker（只用來跑 Qdrant）。

```bash
docker run -d --name qdrant -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  -v "$PWD/qdrant_data:/qdrant/storage" qdrant/qdrant:latest
cp .env.example .env        # 填入 LLM_API_KEY、EMBEDDING_API_KEY、RERANKER_API_KEY
cargo run --release
curl -s http://127.0.0.1:8080/api/v1/health
```

`QDRANT_URL` 指向 Qdrant 的 gRPC 埠 `6334`，不是 REST 埠 `6333`。服務啟動時讀取目前目錄（或其上層目錄）的 `.env`，已存在的環境變數不會被覆寫。

### Docker Compose

```bash
cp .env.example .env
docker compose --profile cpu up -d --build
docker compose ps
curl -s http://127.0.0.1:8080/api/v1/health
```

| Profile | 服務 | 用途 |
| --- | --- | --- |
| 無（永遠啟動） | `qdrant` | 向量庫，資料在 named volume `qdrant_storage` |
| `cpu` | `yuuzu-rag-cpu` | 預設映像，`CARGO_FEATURES=""` |
| `gpu` | `yuuzu-rag-gpu` | `CARGO_FEATURES=local-cuda`，CUDA 12.8 builder 與 runtime，保留 NVIDIA GPU，模型快取在 `yuuzu_models` |
| `docling-cpu` | `docling-serve-cpu` | 掃描件解析，Tesseract OCR，埠 `5001` |
| `docling-gpu` | `docling-serve-gpu` | 掃描件解析，EasyOCR，GPU，模型快取在 `docling_gpu_cache` |

`cpu` 與 `gpu` 擇一啟用，兩者都綁定 `127.0.0.1:8080`。Compose 內 `QDRANT_URL` 固定覆寫為 `http://qdrant:6334`；使用 docling 時在 `.env` 設 `DOCLING_SERVE_URL=http://docling-serve-cpu:5001`（或 `docling-serve-gpu`）。

映像的 `HEALTHCHECK` 以 bash `/dev/tcp` 呼叫 `http://127.0.0.1:8080/api/v1/health`，回 200 即健康（`ok` 或 `degraded`）。若改了 `BIND_ADDR` 的埠，healthcheck 需同步調整。

## 組態預設

`.env.example` 內含三組預設，所有變數名稱與 `src/config.rs` 一致。預設 1 為啟用狀態；切換時取消註解另一組，並把預設 1 中同名的行註解掉，讓每個名稱只出現一次（`cargo run` 透過 dotenvy 採用第一次出現的值，`docker compose` 採用最後一次）。`EMBEDDING_DIM` 決定 Qdrant collection 結構，維度不符時服務拒絕啟動，所以每組預設使用不同的 `QDRANT_COLLECTION`。

| 預設 | 建置 | Embedding | Reranker | Parser |
| --- | --- | --- | --- | --- |
| 1. Pure Custom API + Native Rust Parser + CPU | `cargo build --release` / profile `cpu` | OpenAI `text-embedding-3-small`（1536 維），可換 Google、Cohere、Voyage | Cohere `rerank-v3.5`（`custom_api`） | `native` |
| 2. Local GPU | `--features local-cuda` / profile `gpu` + `docling-gpu` | 本地 `EmbeddingGemma300M`（768 維） | 本地 `jinaai/jina-reranker-v2-base-multilingual` | `docling_serve` + EasyOCR |
| 3. Lightweight Local CPU / Apple Silicon | `--features local-models` 或 `--features local-mps` | 本地 `EmbeddingGemma300MQ` 或 `ParaphraseMLMpnetBaseV2`（768 維） | `none`（Qdrant RRF） | `native` |

LLM 只支援 `openai_compatible`，三組預設都需要 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`。要完全本地化，可指向 Ollama 或 vLLM 上的非中國模型（例如 Google `gemma3`）。

分數門檻：`custom_api` 與 `local` 的分數在 0 到 1 之間，預設門檻 `0.35`；`none` 直接使用 Qdrant RRF 分數，預設門檻 `0.0`。單次請求可用 `score_threshold` 覆寫。

### fastembed 7.8 的 CUDA 與 Metal feature

- `local-cuda` 會開啟 `fastembed/cuda` 與 `fastembed/cudnn`。在 fastembed 7.8 中這兩個 feature 啟用的是 candle 的 CUDA 後端，建置時需要 CUDA toolkit（`nvcc`）與 cuDNN 標頭，因此 compose 的 `gpu` profile 以 `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` 建置，並以 `CUDA_COMPUTE_CAP`（預設 `89`）指定 GPU 架構，因為建置容器內看不到 GPU。
- `local-mps` 會開啟 `fastembed/metal`，同樣是 candle 的 Metal 後端，只在 macOS Apple Silicon 上有效。
- `src/providers/local.rs` 的 `TextEmbedding` 與 `TextRerank` 走 ONNX Runtime，CUDA 或 MPS 時傳入 `AutoDevicePolicy::PreferGPU`，由 fastembed 決定執行裝置。fastembed 預設下載的 ONNX Runtime 為 CPU 版本，GPU 是否實際生效取決於該 ONNX Runtime 是否帶 GPU execution provider；請以 `nvidia-smi` 與推論延遲確認，`/api/v1/health` 的 `resolved_device` 只代表裝置解析結果。
- 這些 feature 也會編譯 fastembed 內的 `qwen3` 模型支援程式碼。程式碼存在不代表會載入權重。`src/config.rs` 在啟動邊界即統一拒絕所有 Provider（含 API 與本地模型）名稱含 `bge`、`baai`、`gte`、`qwen`、`paddle`、`rapidocr`、`multilingual-e5`、`multilinguale5`、`intfloat`、`deepseek` 的組態。

## 非中國模型合規

所有預設、映像與範例都排除中國來源模型與權重。

| 元件 | 採用 | 來源 | 排除 |
| --- | --- | --- | --- |
| 雲端 Embedding | OpenAI `text-embedding-3-*`、Google `gemini-embedding-001`、Cohere `embed-multilingual-v3.0`、Voyage `voyage-3.5` | 美國、美國、加拿大、美國 | BAAI `bge-*`、Alibaba `gte-*` / `qwen-*` |
| 本地 Embedding | `google/embeddinggemma-300m`（`EmbeddingGemma300M` / `EmbeddingGemma300MQ`）、`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`（`ParaphraseMLMpnetBaseV2`） | Google（美國）、UKP Lab（德國） | `intfloat/multilingual-e5-*` |
| Reranker | Cohere `rerank-v3.5`、`jinaai/jina-reranker-v2-base-multilingual`、`none`（RRF） | 加拿大、德國 | `bge-reranker-*` |
| OCR（CPU） | Tesseract，含 `chi_tra` 與 `eng` 語言包 | HP 開發、Google 維護（美國），Apache 2.0 | PaddleOCR、RapidOCR |
| OCR（GPU） | EasyOCR（`ch_tra`、`en`） | JaidedAI（泰國） | PaddleOCR、RapidOCR |
| 版面與表格 | IBM Docling 版面模型與 TableFormer | IBM Research | |
| 原生 PDF | `pdf_oxide`，`default-features = false`，只讀文字層 | Rust crate | `pdf_oxide` 的 PaddleOCR feature |

說明：

- 啟動邊界拒絕 `DOCLING_OCR_ENGINE=rapidocr`，所有 Provider 的 `LLM_MODEL`、`EMBEDDING_MODEL` 與 `RERANKER_MODEL` 名稱含排除字樣時也一律拒絕啟動。
- 官方 docling-serve 映像預載 RapidOCR 權重。`Dockerfile.docling` 兩個 target 都刪除這些權重，關閉啟動預設熱身（`DOCLING_SERVE_LOAD_MODELS_AT_BOOT=false`，避免上游啟動熱身固定嘗試 `auto` OCR 觸發拒收），並同時設定 `DOCLING_SERVE_ALLOWED_OCR_PRESETS`、`DOCLING_SERVE_DEFAULT_OCR_PRESET`、`DOCLING_SERVE_ALLOWED_OCR_KINDS`（CPU：`tesseract,tesserocr`；GPU：`easyocr`）與 `DOCLING_SERVE_DEFAULT_OCR_KIND`，請求無法選用 RapidOCR。RapidOCR 的 Python 套件仍留在上游映像內，但直接對 `docling-serve` 送出 `ocr_engine=rapidocr` 會回傳 HTTP 422 拒收。
- docling-serve 映像基於 CentOS Stream 9，套件庫提供的 Tesseract 為 4.1.1。
- Voyage `rerank-2` 的回應欄位是 `data[]`，`custom_api` 讀取的是 `results[]`，需經 LiteLLM 等轉換 `/rerank` 格式的代理才能使用。

## HTTP API（`/api/v1`）

所有錯誤回應統一使用 JSON 格式 `{"error": {"code": "<MACHINE_CODE>", "message": "<READABLE_MESSAGE>"}}`。服務本身不做身分驗證，`user_groups` 由上游 Gateway 傳入可信值。

| 方法與路徑 | 用途 | 主要回應 |
| --- | --- | --- |
| `GET /api/v1/health` | 健康、裝置、Qdrant 維度檢查、Provider 熔斷狀態 | Qdrant 異常回 503；熔斷開啟回 200 `degraded` |
| `POST /api/v1/kbs/{kb_id}/documents` | multipart 上傳 `file`、`acl_groups`、`template_type`、`effective_date`、`replace_existing` | `kb_id`、`doc_id`、`filename`、`source_hash`、`chunk_count`、`replaced_chunk_count`、`parser` |
| `POST /api/v1/retrieval/test` | 混合檢索、ACL、重排、門檻 | `query`、`chunks`、`total_hits`、`suggest_expand_kb` |
| `POST /api/v1/chat` | 檢索後問答，無命中不呼叫 LLM | `answer`、`citations`、`retrieved_count`、`llm_called`、`suggest_expand_kb` |
| `GET /api/v1/kbs/{kb_id}/chunks` | 依 `(doc_id, chunk_index)` 分頁列出，`limit` 1 到 200，`offset` 0 到 10000 | `kb_id`、`items`、`limit`、`offset`、`has_more` |
| `PATCH /api/v1/chunks/{chunk_id}` | 修改 `content`、`enabled`、`acl_groups` | `chunk`、`reembedded` |
| `DELETE /api/v1/documents/{doc_id}` | 刪除文件所有 chunk，可重複呼叫 | `doc_id`、`deleted_chunks` |

`chunks` 列表是管理端檢視，不套用 ACL 與 `enabled` 過濾。檢索與問答一律在 Qdrant 查詢內套用 `enabled == true`、`acl_groups` 交集 `user_groups`，以及指定時的 `kb_id` 範圍；`user_groups` 全為空白或 `kb_ids: []` 時直接回 0 筆，不呼叫 Embedding 與 LLM。

### curl 驗證腳本

以下腳本對已啟動的服務跑一輪上傳、檢索、問答、修改與刪除，需要 `curl` 與 `jq`，並使用真實 Provider（會產生 API 費用）。

```bash
#!/usr/bin/env bash
set -euo pipefail
BASE=${BASE:-http://127.0.0.1:8080}

printf '# 人資請假辦法\n\n## 特休假\n\n員工到職滿半年享有特休假三日。\n\n| 年資 | 特休天數 |\n| --- | --- |\n| 半年 | 3 |\n| 一年 | 7 |\n' > 人資請假辦法_2026.md

curl -fsS "$BASE/api/v1/health" | jq '{status, resolved_device, qdrant}'

UPLOAD=$(curl -fsS -F "file=@人資請假辦法_2026.md" -F 'acl_groups=["hr"]' -F replace_existing=true \
  "$BASE/api/v1/kbs/kb-hr/documents")
echo "$UPLOAD" | jq .
DOC_ID=$(echo "$UPLOAD" | jq -r .doc_id)

curl -fsS -H 'Content-Type: application/json' \
  -d '{"query":"特休假天數","user_groups":["hr"],"kb_ids":["kb-hr"],"top_k":3}' \
  "$BASE/api/v1/retrieval/test" | jq '{total_hits, suggest_expand_kb, scores: [.chunks[].score]}'

# 無權限群組：應為 0 筆且 llm_called=false
curl -fsS -H 'Content-Type: application/json' \
  -d '{"query":"特休假天數","user_groups":["guest"]}' \
  "$BASE/api/v1/chat" | jq '{retrieved_count, llm_called, citations}'

curl -fsS -H 'Content-Type: application/json' \
  -d '{"query":"特休假有幾天？","user_groups":["hr"]}' \
  "$BASE/api/v1/chat" | jq '{answer, llm_called, citations: [.citations[] | {index, chunk_id, filename, page_no}]}'

CHUNK_ID=$(curl -fsS "$BASE/api/v1/kbs/kb-hr/chunks?doc_id=$DOC_ID&limit=1" | jq -r '.items[0].metadata.chunk_id')
curl -fsS -X PATCH -H 'Content-Type: application/json' -d '{"enabled":false}' \
  "$BASE/api/v1/chunks/$CHUNK_ID" | jq '{reembedded, enabled: .chunk.metadata.enabled}'

curl -fsS -X DELETE "$BASE/api/v1/documents/$DOC_ID" | jq .
curl -fsS -X DELETE "$BASE/api/v1/documents/$DOC_ID" | jq .   # 第二次 deleted_chunks 為 0
```

## 本地驗證技能

`.agents/skills/verify/` 以真實編譯的 `yuuzu-rag`、全新 Qdrant 容器與本地 Provider stub 跑完整使用者路徑，並把每個請求與回應存成 JSON 證據。

```bash
uv run python .agents/skills/verify/scripts/verify.py launch  --run-id selfcheck --evidence-dir .audit/verify-evidence/selfcheck
uv run python .agents/skills/verify/scripts/verify.py doctor  --run-id selfcheck
uv run python .agents/skills/verify/scripts/verify.py drive   --run-id selfcheck --feature all
uv run python .agents/skills/verify/scripts/verify.py cleanup --run-id selfcheck
```

使用的埠為 `16333`、`16334`（Qdrant）、`18080`（yuuzu-rag）、`18099`（stub），cleanup 只移除該次 launch 記錄的 PID 與容器，證據目錄保留。細節見 [.agents/skills/verify/SKILL.md](.agents/skills/verify/SKILL.md)。

## 測試

```bash
docker run -d --name qdrant-test -p 127.0.0.1:6334:6334 qdrant/qdrant:latest
cargo test
```

整合測試預設連 `http://127.0.0.1:6334`，可用 `QDRANT_TEST_URL` 改寫；每個測試建立並刪除自己的 collection。

## 部署注意事項

- 服務本身無狀態，可在 L7 Load Balancer 後跑多副本；`/health` 與 `/chat`、上傳的耗時差距大，負載平衡請用 Least Connections。
- `(kb_id, filename)` 覆寫鎖與進程內限流只在單一實例內有效。多副本同時覆寫同一檔名時，需在部署層讓同一 `kb_id` 的上傳落在同一實例，或另加共享鎖。
- 上傳上限由 `MAX_UPLOAD_BYTES` 控制（預設 50 MB，超過回 413），入庫併發由 `MAX_CONCURRENT_INGEST` 控制（滿載回 429 與 `Retry-After`）。
