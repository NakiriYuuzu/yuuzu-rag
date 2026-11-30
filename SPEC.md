# yuuzu-rag 核心系統規格書

本文件定義 `yuuzu-rag` 企業級多知識庫 RAG 系統的完整核心架構、資料型別契約、Provider 介面、Qdrant 儲存與 Pre-retrieval ACL 規則、HTTP API 介面、容錯與併發控制，以及驗收標準。

## 1. 系統定位與核心設計原則

`yuuzu-rag` 是以單一 Rust 服務二進位為核心的企業多知識庫檢索與問答後端，搭配單節點 Qdrant 提供版面與表格解析、頁碼與座標溯源、邏輯多租戶隔離、Pre-retrieval ACL、中英文混合檢索與跨庫重排。

系統核心不依賴 Python 與 PyTorch。預設建置僅編譯純 Rust 解析器與外部 HTTP Provider，選配 Cargo feature `local-models` 時才透過 ONNX Runtime 啟用本地 Embedding 與 Reranker 模型。當文件包含掃描件 PDF 或高難度合併儲存格表格時，可透過可插拔解析介面切換至外部 `docling-serve` 容器。

### 模型來源合規約束（排除中國模型）

全系統所有預設範例、容器映像與選配本地模型均排除中國來源模型與權重（不採用 PaddleOCR / RapidOCR、BAAI `bge-*`、Alibaba `gte-*` / `qwen-*` 及微軟亞洲研究院 `intfloat/multilingual-e5`）：

- **OCR（透過 `docling_serve` 統一合規 OCR Gateway 容器）**：
  - **GPU 首選：`nemotron_parse`**（美國 NVIDIA `nvidia/Nemotron-3.5-Parse` 0.631B，採 C-RADIOv4 視覺編碼器 + Meta 10 層 mBART 解碼器，OpenMDW-1.1 授權；RTX 3080 BF16 僅約 1.6 GB VRAM、每頁 2–3.8 秒，原生輸出 Markdown、表格與頁面座標 `bboxes`；亦支援 CPU 離線模式）。多頁以批次推論（`NEMOTRON_BATCH_SIZE`，預設 4）；低於 90 DPI 的純影像頁直接以原始點陣重採樣；Nemotron 不讀直排，幾乎讀不出字的直排頁自動改由 `ndlocr_lite` 補位。
  - **CPU 首選：`ndlocr_lite`**（日本國立國會圖書館 NDLOCR-Lite v2，純 CPU ONNX，CC-BY-4.0；支援縱排；輸出中的日文新字體自動轉為繁體字形；同一評測集〔合成劣化掃描＋真實 12 頁混合文件〕關鍵資訊命中率 59%，`tesseract_best` 為 40%，速度約 2.8 倍）；另提供 `tesseract_best`（美國 Google 維護，Apache 2.0，`tessdata_best` 13 MB 浮點 LSTM `chi_tra` / `chi_tra_vert` / `eng`，僅適合乾淨印刷件，搭配 IBM Docling 版面偵測與 TableFormer）、極速 `tesseract`（`tessdata_fast`）與 `tesserocr`（C++ 進程內綁定）。
  - **混合模式：`hybrid`**：OCR gateway 先用本機引擎讀每一頁（CUDA 用 `nemotron_parse`、CPU 用 `ndlocr_lite`），只把本機信心不足的頁面（Nemotron 文字 token 平均機率 < 0.98、或輸出過少而 NDLOCR 讀到更多；NDLOCR 行信心字數加權平均 < 0.92）送往 `DOCLING_VLM_API_*` 指定的 OpenAI 相容視覺模型重讀；遠端失敗的頁面保留本機結果。需 `DOCLING_SERVE_ENABLE_REMOTE_SERVICES=true` 與 `DOCLING_VLM_API_URL` / `DOCLING_VLM_API_MODEL`。
  - **多語經典與 Docling 原生 VLM**：支援 **EasyOCR**（泰國 JaidedAI，Apache 2.0）、**IBM Granite-Docling (`granite_docling`)** / **Granite-Vision (`granite_vision`)** / **SmolDocling (`smoldocling`)**、macOS 原生 **Apple Vision (`ocrmac`)**，以及 **`vlm_api`**（透過 Docling `pipeline=vlm` 呼叫合規 OpenAI 相容 Vision LLM，如 Google Gemini 2.5 Flash、OpenAI GPT-4.1、Mistral Small 3.2 Vision、Ollama Gemma 3 或 vLLM Nemotron-3.5-Parse，零本機 VRAM）。
  - 明確封鎖所有中國來源或 Qwen 基底 OCR／VLM 模型（RapidOCR、PaddleOCR、GOT-OCR、DeepSeek-OCR、Qwen-VL、GLM-OCR、InternVL、MonkeyOCR、Hunyuan-OCR、MinerU、LightOnOCR、Chandra OCR、olmOCR、Surya 2）。
  - `native` 純 Rust 解析器僅解析數位文字層，絕不啟用 `pdf_oxide` 的 PaddleOCR feature。
- **Dense Embedding**：Custom API 範例採 OpenAI、Cohere、Google 或 Voyage AI；本地 ONNX（`fastembed 7.8`）CPU/MPS 採 **`google/embeddinggemma-300m` 量化版（`EmbeddingGemma300MQ`）** 或 **`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`**（德國 UKP Lab），GPU 採 **`google/embeddinggemma-300m`（`EmbeddingGemma300M`）**。
- **Reranker**：Custom API 範例採 **Cohere Rerank 3.5**（加拿大）或 **Voyage Rerank 2**（美國）；純本地零風險合規模式設為 `none`（使用 Qdrant RRF），亦支援選配 **`jinaai/jina-reranker-v2-base-multilingual`**（德國柏林 Jina AI / 美國 Elastic）。

### 架構定型比較（Phase 0 `/architect`）

在模組設計階段評估兩種結構：

1. **元件圖管線模型（Graph Pipeline）**。仿照 Haystack 建立泛型節點註冊表、動態連線圖與執行期型別轉接器。對固定四條流程的服務而言，此設計增加無謂的間接層、序列化開銷與追蹤成本。
2. **單一引擎直連模型（Direct Typed Engine，採用）**。由單一 `RagEngine` 持有各 Provider trait 實例與 `QdrantStore`，直接實作四條強型別 async 工作流：`ingest_document`、`retrieve`、`chat` 與 `chunk CRUD`。

採用方案 2。每份狀態只有單一擁有者，每個動作只有一種執行路徑，呼叫端不必理解管線編排細節。

### 明確非目標（Out of Scope）

以下項目不在 `yuuzu-rag` 核心範圍內：

- 不導入獨立訊息佇列（Kafka、RabbitMQ、Celery）。
- 不建立檢索結果快取（Redis）與靜態 CDN。檢索結果直接受動態 `acl_groups` 與即時 `enabled` 狀態約束，快取檢索結果會引入越權外洩風險。
- 不同時維護雙資料庫（PostgreSQL 與 Qdrant）。所有 Chunk 與文件索引以 Qdrant 單一儲存為主，避免雙寫一致性問題。
- 不為每個 `kb_id` 建立獨立 Qdrant Collection。所有知識庫共用單一 Collection 並以 `kb_id` 進行多租戶邏輯隔離。
- 不做前端介面與使用者身份認證系統。呼叫端或上游 API Gateway 負責驗證使用者身份並傳入可信的 `user_groups`，管理端點由上游 Gateway 控管存取。

---

## 2. 專案目錄與技術棧

### 驗證後核心依賴（Cargo）

- **HTTP 與非同步執行環境**：`axum 0.8`（啟用 `json`、`multipart`、`query`、`tracing`）、`tokio 1`、`tower-http 0.7`（啟用 `limit`、`trace`、`catch-panic`）。
- **向量資料庫**：`qdrant-client 1.20`（gRPC 原生用戶端，啟用 `serde`、`uuid`）。
- **外部 HTTP 用戶端**：`reqwest 0.13`（啟用 `json`、`multipart`、`gzip`）。
- **純 Rust 文件解析與中文分詞**：`pdf_oxide 0.3`（數位 PDF 座標、標題、表格與 CJK 字型解碼）、`docx-rs 0.4`（DOCX 段落與表格）、`jieba-rs 0.11`（中文 `cut_for_search`）、`crc32fast 1.5`、`regex 1`、`sha2 0.10`、`uuid 1.29`（啟用 `v5`、`serde`）。
- **選配本地模型推論（Cargo feature）**：
  - `local-models`：引入 `fastembed 7.8`（ONNX Runtime 推論引擎）。
  - `local-cuda`：啟用 `local-models` 與 `fastembed/cuda`、`fastembed/cudnn`。
  - `local-mps`：啟用 `local-models` 與 `fastembed/metal`（macOS Apple Silicon）。
  - 預設 `default = []`，確保純 Custom API + CPU 建置零 ML Runtime 相依。

### 預期目錄結構

```text
yuuzu-rag/
├── Cargo.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── README.md
├── SPEC.md
├── src/
│   ├── main.rs            # 進入點、Tracing 初始化、設定載入、優雅關閉
│   ├── lib.rs             # 對外模組匯出（供整合測試使用）
│   ├── config.rs          # ComputeDevice、ResolvedDevice、ProviderSettings 與啟動邊界校驗
│   ├── domain.rs          # 核心領域型別、非空群組型別、BBox、CitationItem、API DTO
│   ├── error.rs           # 統一錯誤型別 AppError 與 HTTP 錯誤碼映射
│   ├── resilience.rs      # 逾時、退避重試、熔斷器、入庫併發閘門、限流與 Query Embedding LRU
│   ├── sparse.rs          # CjkSparseEmbedder（英數料號/法條正則 + jieba-rs + CRC32 + log-TF）
│   ├── parser/
│   │   ├── mod.rs         # DocumentParser trait、結構切塊、ProvenanceEnricher、UUIDv5 產生
│   │   ├── native.rs      # 純 Rust 解析器（PDF、DOCX、Markdown、純文字）
│   │   └── docling.rs     # docling-serve HTTP 介面（/v1/convert/file JSON -> prov bboxes）
│   ├── providers/
│   │   ├── mod.rs         # DenseEmbedder、Reranker、ChatLlm trait 與工廠函式
│   │   ├── openai.rs      # OpenAI 相容 ChatLlm 與 DenseEmbedder
│   │   ├── reranker.rs    # CustomApiReranker（POST /rerank）與 NoopReranker
│   │   └── local.rs       # #[cfg(feature = "local-models")] fastembed 本地 Embedding/Reranker
│   ├── store.rs           # QdrantStore（初始化、維度校驗、6 組索引、wait=true、混合檢索、CRUD）
│   ├── engine.rs          # RagEngine（四條核心流程、寫入對帳、單機檔名鎖、CitationExtractor）
│   └── api.rs             # Axum 路由、7 支 /api/v1 端點、大小上限與限流中介層
└── tests/
    ├── unit_components.rs # 邊界設定、CJK Sparse、溯源、門檻、引用、Mock Reranker 測試
    └── integration_acl_kb.rs # 真實 Qdrant + Axum 端對端測試
```

---

## 3. 核心型別契約與啟動邊界校驗

所有外部輸入（環境變數、HTTP 請求、第三方 API 回應、Qdrant payload）都在邊界層一次解析為強型別結構，內部模組不重複檢查合法性。非法組態在啟動時直接中止進程並印出具體缺少或矛盾的環境變數名稱。

### 計算裝置型別

```rust
pub enum ComputeDevice {
    Auto,
    Cpu,
    Cuda,
    Mps,
}

pub enum ResolvedDevice {
    Cpu,
    Cuda,
    Mps,
}
```

裝置解析函式 `resolve_device(requested: ComputeDevice)` 規則如下：

1. 當未啟用 `local-models` feature 時，`Auto` 一律解析為 `Cpu`；若明確要求 `Cuda` 或 `Mps` 且同時設定 `EMBEDDING_PROVIDER=local` 或 `RERANKER_PROVIDER=local`，啟動邊界直接報錯。
2. 當啟用 `local-models` feature 時，`Auto` 依序偵測 `Cuda`（已啟用 `local-cuda` 且偵測到 NVIDIA GPU）、`Mps`（macOS ARM64 且已啟用 `local-mps`），最後退回 `Cpu`。
3. 對外設定與 `/api/v1/health` 統一使用字串 `cpu`、`cuda`、`mps`；在 macOS 上 `mps` 對應 ONNX Runtime Apple Metal 執行後端。

### 解耦 Provider 組態（Tagged Enum）

系統不寫死任何模型名稱、端點位址或 API 金鑰。五組 Provider 全部透過 tagged enum 鎖定合法組合：

```rust
pub enum ParserConfig {
    Native {
        max_chunk_chars: usize,
        chunk_overlap_chars: usize,
    },
    DoclingServe {
        base_url: Url,
        api_key: Option<SecretString>,
        timeout: Duration,
        do_ocr: bool,
        ocr_engine: DoclingOcrEngine, // Tesseract | EasyOcr | OcrMac（禁止 RapidOcr）
        ocr_lang: Vec<String>,        // 例如 ["iso:zh-Hant", "iso:en"]
        do_table_structure: bool,
        table_mode: DoclingTableMode,
        max_chunk_chars: usize,
        chunk_overlap_chars: usize,
    },
}

pub enum LlmConfig {
    OpenAiCompatible {
        base_url: Url,
        api_key: SecretString,
        model: NonEmptyString,
        temperature: f32,
        timeout: Duration,
        extra_headers: HeaderMap,
    },
}

pub enum EmbeddingConfig {
    OpenAiCompatible {
        base_url: Url,
        api_key: SecretString,
        model: NonEmptyString,
        dim: NonZeroUsize,
        batch_size: NonZeroUsize,
        timeout: Duration,
        send_dimensions: bool,
    },
    Local {
        model: NonEmptyString,
        dim: NonZeroUsize,
        batch_size: NonZeroUsize,
        cache_dir: Option<PathBuf>,
    },
}

pub enum SparseConfig {
    CjkNgram, // 預設：純規則 CJK Unicode Bigram + 英數料號/條文正則（零外部詞典）
    CjkJieba, // 選配：jieba-rs cut_for_search + 英數料號/條文正則
}

pub enum RerankerConfig {
    CustomApi {
        base_url: Url,
        api_key: Option<SecretString>,
        model: NonEmptyString,
        timeout: Duration,
        default_score_threshold: f32,
    },
    Local {
        model: NonEmptyString,
        cache_dir: Option<PathBuf>,
        default_score_threshold: f32,
    },
    None {
        default_score_threshold: f32,
    },
}
```

邊界校驗規則：

- `EMBEDDING_PROVIDER=openai_compatible` 缺少 `EMBEDDING_BASE_URL`、`EMBEDDING_MODEL` 或 `EMBEDDING_DIM <= 0` 時，啟動報錯。
- `LLM_EXTRA_HEADERS` 必須為合法 JSON 物件（鍵值皆為字串），非法 JSON 或非物件型別時啟動報錯。
- `RERANKER_PROVIDER=custom_api` 缺少 `RERANKER_BASE_URL` 或 `RERANKER_MODEL` 時，啟動報錯。
- `PARSER_PROVIDER=docling_serve` 缺少 `DOCLING_SERVE_URL` 時，啟動報錯；`DOCLING_OCR_ENGINE` 僅接受非中國引擎 `tesseract`、`easyocr`、`ocrmac`，傳入 `rapidocr` 時啟動報錯。
- 未編譯 `local-models` feature 卻設定 `EMBEDDING_PROVIDER=local` 或 `RERANKER_PROVIDER=local` 時，啟動報錯並提示重新啟用對應 Cargo feature。
- **模型來源排除統一於組態邊界執行**：`src/config.rs` 的 `ensure_allowed_origin` 是唯一檢查點，對所有 Provider（API 與 Local 一視同仁）的 `LLM_MODEL`、`EMBEDDING_MODEL`（`openai_compatible` 與 `local`）、`RERANKER_MODEL`（`custom_api` 與 `local`）於解析時檢查；模型名稱（不分大小寫）含 `bge`、`baai`、`gte`、`qwen`、`paddle`、`rapidocr`、`multilingual-e5`、`multilinguale5`、`intfloat`、`deepseek` 任一片段即啟動報錯並指出變數名稱。內部 Provider 模組不再重複檢查。

### 核心領域型別

```rust
pub struct BBox {
    pub page_no: u32,
    pub l: f32,
    pub t: f32,
    pub r: f32,
    pub b: f32,
    pub coord_origin: String, // 例如 "BOTTOMLEFT" 或 "TOPLEFT"
}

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

pub enum KbScope {
    AllAuthorized,            // 請求 kb_ids 為 null/省略
    Restricted(Vec<String>),  // 請求明確指定 kb_ids（含空陣列）
}

pub struct RetrievalFilterSpec {
    pub user_groups: Vec<String>, // 去空白與去重後若為空，檢索層直接短路回傳 0 筆
    pub kb_scope: KbScope,
}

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
```

---

## 4. 文件解析、溯源與分詞規格

### 可插拔解析介面（`DocumentParser`）

```rust
#[async_trait]
pub trait DocumentParser: Send + Sync {
    fn kind(&self) -> &'static str;
    async fn parse(&self, filename: &str, bytes: &[u8]) -> Result<Vec<RawParsedChunk>, AppError>;
}
```

所有檔案上傳處理都保留原始 UTF-8 `filename`（完整支援中文檔名），不依賴系統暫存檔路徑推斷檔名。解析完成後不將上傳檔長期寫留於本機磁碟，維持服務無狀態。

#### 1. `native` 純 Rust 解析器（預設）

- **PDF（`.pdf`）**：使用 `pdf_oxide` 逐頁解析文字區塊、字型/大綱標題、表格結構與精確座標 `BBox`（含 `page_no`、`l`、`t`、`r`、`b`、`coord_origin`），完整支援 CJK 字型解碼。
- **DOCX（`.docx`）**：使用 `docx-rs` 解析標題層級（Heading 1 至 Heading 6）、段落與表格（轉成 Markdown 表格保留欄位對齊）。DOCX 本身無版面座標，`page_no` 為 `None`、`bboxes` 為空陣列。
- **Markdown / 純文字（`.md`、`.txt`）**：以 `#` 標題追蹤章節階層，保留 Markdown 表格區塊不被硬切在列中間，`page_no` 為 `None`、`bboxes` 為空陣列。
- 超過 `max_chunk_chars` 的區塊依段落與句子邊界切分並套用 `chunk_overlap_chars`，同時保留所屬章節 `headings` 與聚合後的 `bboxes`。

#### 2. `docling_serve` HTTP 解析器（選配）

- 呼叫外部 `docling-serve` 的 `POST /v1/convert/file`（`multipart/form-data`），指定 `to_formats=["json"]`、`do_ocr`、`ocr_engine`（`tesseract`、`easyocr` 或 `ocrmac`）、`ocr_lang`（如 `iso:zh-Hant`、`iso:en`）、`do_table_structure`、`table_mode`。
- 不依賴 `/v1/chunk/hybrid/file`（因該端點只回傳 `doc_items` JSON Pointer 而不內嵌座標），改由 Rust 端讀取完整 `DoclingDocument` JSON 中的 `texts`、`tables`、`groups` 與每個元素的 `prov`（含 `page_no` 與 `bbox`），將表格轉為 Markdown 並組裝成帶完整 `headings`、`page_no`、`bboxes` 的 `RawParsedChunk`。

### 溯源增強與確定性 ID（`ProvenanceEnricher`）

1. 過濾去空白後為空的片段。
2. 若 `headings` 非空，於內容開頭補上 `[章節: H1 > H2]\n` 前綴（若已具相同前綴則不重複補加）。
3. `page_no` 取所有 `bboxes` 中最小的 `page_no`（若無 `bboxes` 則保留原本 `page_no` 或 `None`）。
4. 計算檔案位元組的 SHA-256 作為 `source_hash`。
5. 以 UUIDv5 產生確定性 `doc_id` 與 `chunk_id`：
   - `doc_id = uuid5(NAMESPACE_YUUZU_DOC, "replace:{len(kb_id)}:{kb_id}:{len(filename)}:{filename}:{source_hash}")`（以位元組長度前綴分隔可變欄位，杜絕含 `:` 的 `kb_id`/`filename` 跨知識庫碰撞；若 `replace_existing=false` 則改採 `versioned:` 前綴並附帶獨立上傳 UUID）。
   - `chunk_id = uuid5(NAMESPACE_YUUZU_CHUNK, "{kb_id}:{doc_id}:{chunk_index}")`。
6. 寫入完整 `ChunkMetadata`，且不保留任何肥大的原始解析中介結構。

### 中英文混合稀疏向量（`CjkSparseEmbedder`）

完全於純 Rust CPU 執行，零 GPU 負擔，且不依賴容器暫存檔案系統寫入快取。支援 `SPARSE_PROVIDER=cjk_ngram`（預設，零簡體詞典且對繁體中文專有名詞零未登錄詞遺漏）與 `SPARSE_PROVIDER=cjk_jieba`（選配 `jieba-rs`）：

1. 使用正則先抽離兩類精準詞元並轉小寫：
   - 英數複合料號與代碼：`[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)*`（確保 `RMA-2026`、`ISO-9001` 完整保留，同時保留拆開的子詞以兼顧部分比對）。
   - 中文條文編號：`第[0-9一二三四五六七八九十百千]+[條項款目章節]`（確保 `第14條` 完整命中）。
2. 其餘連續 CJK 字元片段依 `SPARSE_PROVIDER` 處理：
   - `cjk_ngram`（預設）：對長度為 1 的中文段輸出該字元，長度大於等於 2 的中文段輸出滑動 Bigram（重疊雙字詞），完全不依賴外部詞庫。
   - `cjk_jieba`：交由 `jieba-rs` 的 `cut_for_search` 切詞，過濾空白與純標點。
3. 每個詞元以確定性 `crc32fast::hash(token.as_bytes())` 映射到 `u32` 索引桶。
4. 先以 `BTreeMap<u32, u32>` 聚合同一桶位詞頻，保證輸出 `indices` 嚴格遞增且無重複，再以對數詞頻 `1.0 + (tf as f32).ln()` 計算權重輸出為 Qdrant `SparseVector`。

---

## 5. Provider 規格與分數校準契約

### 1. LLM Provider（`LLM_PROVIDER=openai_compatible`）

- 呼叫 `{LLM_BASE_URL}/chat/completions`（相容 OpenAI、LiteLLM、vLLM、Ollama、OpenRouter 與自架 Proxy）。
- 支援 `LLM_API_KEY`（Bearer Token）、`LLM_MODEL`、`LLM_TEMPERATURE`、`LLM_TIMEOUT_SECS`、`LLM_EXTRA_HEADERS`。
- System prompt 嚴格指示模型只根據提供的編號片段 `[1]`、`[2]` 回答，禁止編造未出現在片段中的資訊，並在引用事實後標註對應 `[編號]`。

### 2. Dense Embedding Provider（`EMBEDDING_PROVIDER=openai_compatible | local`）

- **`openai_compatible`**：分批（依 `EMBEDDING_BATCH_SIZE`）呼叫 `{EMBEDDING_BASE_URL}/embeddings`。預設不送出 OpenAI 專有的 `dimensions` 欄位（避免 Ollama、vLLM、TEI 拒絕未知參數），僅於 `EMBEDDING_SEND_DIMENSIONS=true` 時送出。收到回應後在邊界嚴格驗證每筆向量維度等於 `EMBEDDING_DIM`，否則回傳錯誤。
- **`local`**：透過 `fastembed::TextEmbedding` 搭配 `ResolvedDevice` 對應的 ONNX Runtime execution provider 執行，並包入 `tokio::task::spawn_blocking` 避免阻塞非同步事件迴圈。

### 3. Reranker Provider（`RERANKER_PROVIDER=custom_api | local | none`）

- **`custom_api`**：呼叫 `{RERANKER_BASE_URL}/rerank`（或完整路徑），送出 `{"model", "query", "documents", "top_n"}`，相容 Cohere、Jina、vLLM、TEI、Xinference、LiteLLM 的回應格式（解析 `results[].index` 搭配 `relevance_score` 或 `score`）。越界索引直接拒絕並報錯。
- **`local`**：透過 `fastembed::TextRerank` 執行跨編碼器重排，並將原始分數以 sigmoid 正規化至 `[0.0, 1.0]` 區間（若模型尚未正規化）。
- **`none`**：透傳 Qdrant RRF 原始排序與分數。

### 分數尺度與門檻契約

因三種 Reranker 的分數範圍不同，每種模式各自持有清楚的預設 `score_threshold`（均可由環境變數與單次請求的 `score_threshold` 覆寫）：

- `custom_api` 與 `local`：分數尺度為 `[0.0, 1.0]`，預設門檻 `0.35`。
- `none`：分數為 Qdrant RRF 融合值（典型值約 `0.01` 至 `1.0`），預設門檻 `0.0`（或由呼叫端依 RRF 尺度傳入）。

`ThresholdFilter` 嚴格濾除 `score < effective_threshold` 的片段。

---

## 6. Qdrant 儲存模型與 Pre-retrieval ACL

### Collection 結構與啟動維度校驗

所有知識庫共用單一 Collection（名稱由 `QDRANT_COLLECTION` 指定，預設 `yuuzu_rag_chunks`）：

- **Named Dense Vector**：名稱 `text-dense`，距離函式 `Cosine`，維度必須等於 `EMBEDDING_DIM`。
- **Named Sparse Vector**：名稱 `text-sparse`（啟用點積計分）。
- **Payload Indexes（啟動自動確保存在）**：
  - `kb_id`：`Keyword`，設定 **`is_tenant = true`**（啟用 Qdrant 多租戶資料局部性優化，並相容未來按 `kb_id` 原生分片）。
  - `acl_groups`：`Keyword`。
  - `enabled`：`Bool`。
  - `doc_id`：`Keyword`。
  - `filename`：`Keyword`。
  - `chunk_index`：`Integer`。

啟動階段檢查流程：

1. 若 Collection 不存在，自動以 `EMBEDDING_DIM` 建立 Collection 與上述 6 組 Payload Index。
2. 若 Collection 已存在，讀取 `collection_info.config.params.vectors_config` 中的 `text-dense` 維度與距離函式及 `sparse_vectors_config` 中的 `text-sparse` 設定。若 `text-dense` 維度不等於 `EMBEDDING_DIM`、距離不是 `Cosine` 或缺少 `text-sparse`，進程立即以非零退出碼中止啟動並輸出期望值與實際值。
3. 已存在的 Payload Index 必須與上表型別一致，且 `kb_id` 必須是 `is_tenant = true` 的 Keyword 索引；任何漂移都以 `AppError::Config` 中止啟動並指出漂移欄位（缺少的索引才會自動補建）。

### 強一致寫入語意

所有變更狀態的 Qdrant 操作（`upsert_points`、`set_payload`、`delete_points`）一律傳入 **`wait = true`**，確保回應 HTTP 200 前索引與 payload 變更已同步落地。此約束保證 `PATCH /api/v1/chunks/{chunk_id}` 停用 Chunk 或調整 `acl_groups` 後，緊接著的下一次檢索立即反映新狀態。

### 嚴格 Pre-retrieval ACL 規則

1. 權限過濾與 `kb_id` 過濾一律下推至 Qdrant `QueryPoints` 的 `Filter`（同時套用於 Dense prefetch 與 Sparse prefetch 兩路），絕不把無權限片段拉回應用層或塞進 LLM Prompt 過濾。
2. Qdrant 過濾條件固定為：
   - `enabled == true`
   - `acl_groups` MatchAny `user_groups`
   - 當 `kb_scope` 為 `KbScope::Restricted(kb_ids)` 時，加上 `kb_id` MatchAny `kb_ids`
3. **空集合短路不變量**：
   - `user_groups` 去除空白後為空時，不查詢 Qdrant、不呼叫 Embedding 或 LLM，直接回傳 0 筆。
   - `kb_ids` 明確傳入空陣列 `[]`（`KbScope::Restricted(vec![])`）時，同樣直接短路回傳 0 筆，絕不靜默放寬為全庫查詢。
4. **`suggest_expand_kb` 零洩漏規則**：
   - 僅依 `!spec.is_empty_access() && matches!(kb_scope, KbScope::Restricted(ref ids) if !ids.is_empty()) && filtered_chunks.is_empty()` 決定是否為 `true`（`user_groups` 為空時必為 `false`）。
   - 不跨庫探測其他未選定或無權限知識庫是否存在命中，避免側錄資訊外洩。

### 冪等覆寫與單筆更新流程

- **先寫後清（Write-then-Reconcile）**：當 `replace_existing=true` 上傳檔案時，先取得該 `(kb_id, filename)` 的單機非同步互斥鎖，完整執行解析、Sparse/Dense 向量化與 `upsert_points(..., wait=true)`。確認新版本全部寫入成功後，再以 Qdrant `Filter`（`must: [kb_id == X, filename == Y]` 且 `must_not: [has_id(new_chunk_ids)]`）刪除所有不在本次寫入清單中的舊點位（`wait=true`）。此規則同時涵蓋「新版內容變短」、「相同檔案調整切塊參數後重入庫」與「中途失敗保留舊版」三種情境，確保總 Chunk 數嚴格收斂。
- **同檔名寫入序列化**：上傳、`PATCH /api/v1/chunks/{chunk_id}` 與 `DELETE /api/v1/documents/{doc_id}` 共用同一把 per-`(kb_id, filename)` 互斥鎖。PATCH 先讀點位取得 `(kb_id, filename)`，取鎖後**重新讀取**（等待期間被刪除或覆寫則回傳 `404`），整個重算向量與寫回都在鎖內完成；DELETE 先列出該 `doc_id` 的所有 `(kb_id, filename)`，依字典序取鎖（避免死結）後再刪除。藉此杜絕遺失更新、已刪除點位復活與 ACL 回退。
- **單筆 Chunk 更新分流**：`PATCH /api/v1/chunks/{chunk_id}` 先向 Qdrant 讀取現有點位，不存在即回傳 `404`。若請求只修改 `enabled` 或 `acl_groups`（`content` 未變動），直接呼叫 `set_payload(..., wait=true)`，不重算向量也不呼叫 Embedding Provider；僅於 `content` 實際改變時重算 Sparse 與 Dense 向量並保留原有 `kb_id`、`doc_id`、`filename`、`page_no`、`headings`、`bboxes` 覆寫寫回。

---

## 7. HTTP API 規格（`/api/v1`）

所有錯誤回應統一格式：`{"error": {"code": "<MACHINE_CODE>", "message": "<READABLE_MESSAGE>"}}`。

### 1. `GET /api/v1/health`
回傳即時健康狀態、解析後裝置、Qdrant 連線與維度校驗結果、以及各 Provider 狀態與熔斷狀態。Qdrant 異常時回傳 `503`（`status: "error"`）；Qdrant 正常但外部 LLM/Reranker 處於熔斷開啟時回傳 `200`（`status: "degraded"`），不因外部端點短暫抖動導致進程被誤殺。

### 2. `POST /api/v1/kbs/{kb_id}/documents`
`multipart/form-data` 上傳文件。欄位：`file`、`acl_groups`（JSON 字串陣列或逗號分隔非空群組）、`template_type`（選填，預設 `"general"`）、`effective_date`（選填）、`replace_existing`（選填，預設 `true`）。
回傳 `200`：`{"kb_id", "doc_id", "filename", "source_hash", "chunk_count", "replaced_chunk_count", "parser"}`。

### 3. `POST /api/v1/retrieval/test`
請求 JSON：`{"query", "user_groups", "kb_ids"?, "top_k"?, "score_threshold"?, "candidate_k"?}`（`top_k` 預設 `5`、上限 `50`）。
依序執行雙路查詢編碼、Qdrant 混合 RRF 檢索（套用 Pre-retrieval ACL）、Reranker 重排與 `ThresholdFilter` 過濾。
回傳 `200`：`{"query", "chunks": [...], "total_hits", "suggest_expand_kb"}`。

### 4. `POST /api/v1/chat`
請求 JSON：`{"query", "user_groups", "kb_ids"?, "top_k"?, "score_threshold"?}`。
先執行完整 `retrieve`。若命中筆數為 `0`，**嚴格不呼叫 LLM**，直接回傳固定無依據回覆、`citations: []`、`llm_called: false` 與 `suggest_expand_kb`。若命中非空，呼叫 LLM 生成附 `[1]`、`[2]` 標記的回答，經 `CitationExtractor` 解析合法編號（自動忽略越界編號如 `[99]` 並去重）映射回結構化 `citations`。
回傳 `200`：`{"answer", "citations": [CitationItem], "retrieved_count", "llm_called", "suggest_expand_kb"}`。

### 5. `GET /api/v1/kbs/{kb_id}/chunks`
查詢參數：`doc_id`（選填）、`limit`（預設 `20`，邊界 `1..=200`）、`offset`（預設 `0`，邊界 `0..=10000`）。依 `(doc_id, chunk_index)` 穩定排序回傳片段內容與完整 metadata。
回傳 `200`：`{"kb_id", "items": [...], "limit", "offset", "has_more"}`。

### 6. `PATCH /api/v1/chunks/{chunk_id}`
請求 JSON：`{"content"?, "enabled"?, "acl_groups"?}`（至少提供一個欄位；`acl_groups` 不可為空陣列；`content` 不可全空白）。查無 `chunk_id` 回傳 `404`。
回傳 `200`：`{"chunk": {...}, "reembedded": bool}`。

### 7. `DELETE /api/v1/documents/{doc_id}`
刪除該 `doc_id` 下所有 Qdrant 點位（`wait=true`）。重複呼叫同一 `doc_id` 具冪等性，回傳 `200`：`{"doc_id", "deleted_chunks": u64}`。

---

## 8. 容錯、併發隔離與運維控制

以下防護全部以純 Rust 進程內機制實作，不增加外部基礎設施：

1. **全鏈路超時**：LLM、Embedding、Reranker、`docling-serve` 與 Qdrant 皆設定顯式 connect timeout 與 request timeout，全部由環境變數控制。
2. **錯誤分類退避重試**：外部 HTTP 呼叫僅對網路連線錯誤、逾時、`429`、`502`、`503`、`504` 執行有限次 Exponential Backoff 加 Random Jitter（預設最多重試 2 次）；對 `400`、`401`、`403`、`404`、`422` 立即失敗絕不重試，且絕不靜默吞錯。
3. **輕量上游熔斷器（Circuit Breaker）**：針對外部 HTTP Provider 維護獨立的連續失敗計數狀態機（Closed / Open / Half-Open）。熔斷失敗分類與重試資格分開：連線錯誤、逾時、`429`、所有 `5xx`（含不重試的 `500`）與無法解析的回應計為失敗；`400`、`401`、`403`、`404`、`422` 等用戶端錯誤既不計入也不重置連續失敗計數。連續失敗達門檻（預設 `5` 次）即開啟熔斷（冷卻預設 `30` 秒），冷卻期內直接回傳 `503` 防止請求堆積雪崩，冷卻後放行單筆探測恢復。
4. **計算隔離與入庫背壓（Fail Small）**：
   - 文件解析、`jieba-rs` 與選配的本地 `fastembed` 推論全部經由 `tokio::task::spawn_blocking` 執行，絕不阻塞 `tokio` 非同步 I/O 執行緒，確保 `/api/v1/health` 與線上查詢維持低延遲。
   - 使用 `tokio::sync::Semaphore` 限制同時入庫解析併發數（`MAX_CONCURRENT_INGEST`，預設 `4`）；許可在讀取 multipart 本文**之前**取得，滿載時立即回傳 `HTTP 429` 並附 `Retry-After` 標頭，不先緩衝上傳內容。
   - 使用 `axum::extract::DefaultBodyLimit` 限制單檔上傳上限（`MAX_UPLOAD_BYTES`，預設 `52428800` 即 50 MB），超限回傳 `413 Payload Too Large`。
5. **進程內限流（Token Bucket）**：對查詢與上傳端點實施可設定的進程內速率限制（`RATE_LIMIT_RPS`、`RATE_LIMIT_BURST`，設為 `0` 時停用），超限回傳 `HTTP 429` 與 `Retry-After`。
6. **Query Dense Embedding 有界 LRU 快取**：僅針對「查詢文字對應的 Dense 向量」提供選配的進程內有界 LRU 快取（`QUERY_EMBED_CACHE_CAPACITY` 預設 `512`、`QUERY_EMBED_CACHE_TTL_SECS` 預設 `300`，容量設為 `0` 即停用）。此快取與使用者群組、知識庫、Chunk 啟用狀態完全無關，零越權風險。
7. **水平擴展與無狀態界線**：本體為無狀態 HTTP 服務，未來於 L7 Load Balancer 後部屬多副本時，LB 演算法應選用 Least Connections（因 `/health` 與 `/chat`、`/documents` 耗時相差數個數量級）。同時需注意單機 per-`(kb_id, filename)` 覆寫鎖與進程內限流為單實例有效，多實例並行覆寫同檔名須於部署層或共享鎖層協調。

---

## 9. 容器部署與組態範例

- **`Dockerfile`**：多階段建置（Rust builder + 精簡 Debian runtime 映像）。支援建置參數 `ARG CARGO_FEATURES=""`（預設空字串建出數十 MB 零 PyTorch/零 ML Runtime 映像；可傳入 `local-models` 或 `local-cuda` 切換本地 ONNX CPU/CUDA 映像）。
- **`Dockerfile.docling`（選配掃描件解析映像）**：基於官方 `docling-serve-cpu` 與 `docling-serve-cu128` 疊加非中國 OCR 依賴；CPU 變體安裝 `tesseract-ocr`、`tesseract-ocr-chi-tra` 與 `tesseract-ocr-eng` 並預設 `DOCLING_OCR_ENGINE=tesseract`，GPU 變體預載 EasyOCR（PyTorch CUDA）並掛載持久快取目錄，絕不回落 RapidOCR。
- **`docker-compose.yml`**：包含 `qdrant`、`yuuzu-rag-cpu`（`profiles: ["cpu"]`）、`yuuzu-rag-gpu`（`profiles: ["gpu"]`，含 NVIDIA device reservation），以及選配的 `docling-serve-cpu` / `docling-serve-gpu`（`profiles: ["docling-cpu"]` / `["docling-gpu"]`）。
- **`.env.example`**：提供三組完整可直接套用的非中國模型組態範本：
  1. `Pure Custom API + Native Rust Parser + CPU`（預設零 ML 依賴，OpenAI / Cohere / Google / Voyage 相容端點）。
  2. `Local GPU (CUDA ONNX google/embeddinggemma-300m + docling-serve-gpu EasyOCR)`。
  3. `Lightweight Local CPU / Apple Silicon MPS (EmbeddingGemma300MQ / paraphrase-multilingual-mpnet-base-v2 + Native Rust Parser)`。

---

## 10. 驗收標準（Done Means）

所有項目均須以真實啟動的服務與測試命令產出可覆驗的證據，不接受假實作、註解掉的檢查或放寬斷言：

1. **乾淨啟動與健康檢查**：從空 Qdrant 資料目錄實際啟動 Qdrant 與 `yuuzu-rag`，`GET /api/v1/health` 回報真實 `resolved_device`、Qdrant Collection 維度校驗通過與各 Provider 狀態。
2. **雙知識庫真實讀寫與安全驗證**：上傳 2 份含表格與章節標題的測試文件（含中文檔名）至不同 `kb_id` 與不同 `acl_groups`，完成以下 5 項實測：
   - 無權限群組呼叫 `/api/v1/retrieval/test` 與 `/api/v1/chat` 命中為 `0`，且 `llm_called=false`。
   - 顯式鎖定 `kb_ids` 僅回傳指定庫片段；查無高於 `score_threshold` 片段時回傳 `suggest_expand_kb=true` 且 `llm_called=false`。
   - `PATCH /api/v1/chunks/{chunk_id}` 停用單一 Chunk 後，下一次檢索立即不再命中；修改 `content` 後重新檢索立即命中新關鍵字，且未改 `content` 時 `reembedded=false`。
   - 同檔名重複上傳且 `replace_existing=true`（含新版變短情境）時，舊版 Chunk 完整清除、總數收斂。
   - `/api/v1/chat` 回傳結構化 `citations`，每筆皆能對應回實際存在的 `chunk_id`、`kb_id`、`page_no` 與 `bboxes`。
3. **自動化測試與反證抽檢**：`cargo test` 單元與整合測試全數通過，並至少針對一項核心安全測試（ACL 過濾或 `ThresholdFilter`）故意破壞實作確認測試確實失敗，再還原確認通過。
4. **本地驗證技能自測**：透過 `/create-verification-skill` 於 `.agents/skills/verify/` 產出含 `Launch / Doctor / Drive / Evidence / Cleanup` 與 Feature Map 的本地驗證技能，完整實跑一次並保留證據檔。
5. **最終品質把關**：依序通過 `/interrogate` 多模型對抗審查（處置真實缺陷並重跑驗證）、`/no-comments` 註解淨化與 `/unslop` 文件精煉。
