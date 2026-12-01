use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use secrecy::SecretString;
use serde::Serialize;
use url::Url;

use crate::domain::NonEmptyString;
use crate::error::AppError;

const DEFAULT_BIND_ADDR: &str = "0.0.0.0:8080";
const DEFAULT_QDRANT_COLLECTION: &str = "yuuzu_rag_chunks";
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
const CUSTOM_RERANKER_DEFAULT_THRESHOLD: f32 = 0.35;
const NONE_RERANKER_DEFAULT_THRESHOLD: f32 = 0.0;
const LOCAL_MODELS_HINT: &str = "this binary was built without the `local-models` Cargo feature; rebuild with --features local-models (or local-cuda / local-mps)";
const EXCLUDED_MODEL_MARKERS: [&str; 22] = [
    "bge",
    "baai",
    "gte",
    "qwen",
    "paddle",
    "rapidocr",
    "multilingual-e5",
    "multilinguale5",
    "intfloat",
    "deepseek",
    "got_ocr",
    "got-ocr",
    "glm-ocr",
    "glm_ocr",
    "internvl",
    "monkeyocr",
    "hunyuan",
    "mineru",
    "lightonocr",
    "chandra",
    "olmocr",
    "surya-ocr-2",
];

pub fn ensure_allowed_origin(variable: &str, model: &str) -> Result<(), AppError> {
    let lowered = model.to_ascii_lowercase();
    match EXCLUDED_MODEL_MARKERS
        .iter()
        .find(|marker| lowered.contains(*marker))
    {
        Some(marker) => Err(AppError::Config(format!(
            "{variable}={model:?} is excluded by the model-origin policy (matched `{marker}`)"
        ))),
        None => Ok(()),
    }
}

pub fn parse_http_url(variable: &str, raw: &str) -> Result<Url, AppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AppError::Config(format!(
            "{variable} is required but missing or blank"
        )));
    }
    let url = Url::parse(trimmed)
        .map_err(|e| AppError::Config(format!("{variable}={trimmed:?} is not a valid URL: {e}")))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(AppError::Config(format!(
            "{variable}={trimmed:?} must use the http or https scheme"
        )));
    }
    Ok(url)
}

fn insert_sensitive_header(
    headers: &mut HeaderMap,
    variable: &str,
    name: &str,
    value: &str,
) -> Result<(), AppError> {
    let invalid = |reason: String| AppError::Config(format!("{variable} is invalid: {reason}"));
    let header_name = HeaderName::from_bytes(name.as_bytes())
        .map_err(|e| invalid(format!("header name {name:?} is not valid ({e})")))?;
    let mut header_value = HeaderValue::from_str(value)
        .map_err(|e| invalid(format!("header {name:?} value is not valid ({e})")))?;
    header_value.set_sensitive(true);
    headers.insert(header_name, header_value);
    Ok(())
}

pub fn parse_extra_headers_json(variable: &str, raw: &str) -> Result<HeaderMap, AppError> {
    let mut headers = HeaderMap::new();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(headers);
    }
    let invalid = |reason: String| AppError::Config(format!("{variable} is invalid: {reason}"));
    let value: serde_json::Value =
        serde_json::from_str(trimmed).map_err(|e| invalid(format!("not valid JSON ({e})")))?;
    let serde_json::Value::Object(map) = value else {
        return Err(invalid("must be a JSON object of string values".to_owned()));
    };
    for (name, value) in map {
        let serde_json::Value::String(value) = value else {
            return Err(invalid(format!("header {name:?} must have a string value")));
        };
        insert_sensitive_header(&mut headers, variable, &name, &value)?;
    }
    Ok(headers)
}

pub fn parse_extra_headers_map(
    variable: &str,
    map: &HashMap<String, String>,
) -> Result<HeaderMap, AppError> {
    let mut headers = HeaderMap::new();
    for (name, value) in map {
        insert_sensitive_header(&mut headers, variable, name, value)?;
    }
    Ok(headers)
}

pub fn extra_header_names(headers: &HeaderMap) -> Vec<String> {
    headers
        .keys()
        .map(|k| k.as_str().to_owned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    Auto,
    Cpu,
    Cuda,
    Mps,
}

impl FromStr for ComputeDevice {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "mps" => Ok(Self::Mps),
            other => Err(format!(
                "unknown device `{other}`, expected auto | cpu | cuda | mps"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolvedDevice {
    Cpu,
    Cuda,
    Mps,
}

impl ResolvedDevice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Mps => "mps",
        }
    }
}

impl fmt::Display for ResolvedDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceProbe {
    pub local_models: bool,
    pub cuda_compiled: bool,
    pub cuda_detected: bool,
    pub mps_compiled: bool,
    pub mps_detected: bool,
}

impl DeviceProbe {
    pub fn detect() -> Self {
        let cuda_compiled = cfg!(any(feature = "local-cuda", feature = "local-directml"));
        let mps_compiled = cfg!(feature = "local-mps");
        Self {
            local_models: cfg!(feature = "local-models"),
            cuda_compiled,
            cuda_detected: cuda_compiled && nvidia_driver_present(),
            mps_compiled,
            mps_detected: mps_compiled && cfg!(all(target_os = "macos", target_arch = "aarch64")),
        }
    }

    pub fn cuda_usable(&self) -> bool {
        self.local_models && self.cuda_compiled && self.cuda_detected
    }

    pub fn mps_usable(&self) -> bool {
        self.local_models && self.mps_compiled && self.mps_detected
    }
}

fn nvidia_driver_present() -> bool {
    if cfg!(target_os = "windows") {
        std::env::var_os("SystemRoot")
            .map(|root| {
                PathBuf::from(root)
                    .join("System32")
                    .join("nvcuda.dll")
                    .exists()
            })
            .unwrap_or(false)
    } else {
        const LINUX_CUDA_MARKERS: [&str; 5] = [
            "/proc/driver/nvidia/version",
            "/dev/nvidiactl",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/lib/wsl/lib/libcuda.so.1",
        ];
        LINUX_CUDA_MARKERS
            .iter()
            .any(|path| std::path::Path::new(path).exists())
    }
}

pub fn resolve_device(
    requested: ComputeDevice,
    probe: &DeviceProbe,
) -> Result<ResolvedDevice, AppError> {
    match requested {
        ComputeDevice::Cpu => Ok(ResolvedDevice::Cpu),
        ComputeDevice::Auto if probe.cuda_usable() => Ok(ResolvedDevice::Cuda),
        ComputeDevice::Auto if probe.mps_usable() => Ok(ResolvedDevice::Mps),
        ComputeDevice::Auto => Ok(ResolvedDevice::Cpu),
        ComputeDevice::Cuda if probe.cuda_usable() => Ok(ResolvedDevice::Cuda),
        ComputeDevice::Cuda => Err(AppError::Config(format!(
            "COMPUTE_DEVICE=cuda is unavailable (local_models={}, local-cuda compiled={}, NVIDIA driver detected={})",
            probe.local_models, probe.cuda_compiled, probe.cuda_detected
        ))),
        ComputeDevice::Mps if probe.mps_usable() => Ok(ResolvedDevice::Mps),
        ComputeDevice::Mps => Err(AppError::Config(format!(
            "COMPUTE_DEVICE=mps is unavailable (local_models={}, local-mps compiled={}, Apple Silicon detected={})",
            probe.local_models, probe.mps_compiled, probe.mps_detected
        ))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoclingOcrEngine {
    Tesseract,
    TesseractBest,
    TesserOcr,
    EasyOcr,
    NemotronParse,
    NdlOcrLite,
    GraniteDocling,
    GraniteVision,
    SmolDocling,
    VlmApi,
    Hybrid,
    OcrMac,
}

impl DoclingOcrEngine {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tesseract => "tesseract",
            Self::TesseractBest => "tesseract_best",
            Self::TesserOcr => "tesserocr",
            Self::EasyOcr => "easyocr",
            Self::NemotronParse => "nemotron_parse",
            Self::NdlOcrLite => "ndlocr_lite",
            Self::GraniteDocling => "granite_docling",
            Self::GraniteVision => "granite_vision",
            Self::SmolDocling => "smoldocling",
            Self::VlmApi => "vlm_api",
            Self::Hybrid => "hybrid",
            Self::OcrMac => "ocrmac",
        }
    }

    /// Engines that send page images to `DOCLING_VLM_API_*`: every page (`vlm_api`) or only the
    /// pages the gateway's local engine is unsure of (`hybrid`).
    pub fn uses_vlm_api(self) -> bool {
        matches!(self, Self::VlmApi | Self::Hybrid)
    }

    pub fn is_vlm_pipeline(self) -> bool {
        matches!(
            self,
            Self::GraniteDocling | Self::GraniteVision | Self::SmolDocling
        )
    }
}

impl FromStr for DoclingOcrEngine {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        ensure_allowed_origin("DOCLING_OCR_ENGINE", value).map_err(|error| match error {
            AppError::Config(message) => message,
            other => other.to_string(),
        })?;
        match value.to_ascii_lowercase().as_str() {
            "tesseract" => Ok(Self::Tesseract),
            "tesseract_best" => Ok(Self::TesseractBest),
            "tesserocr" => Ok(Self::TesserOcr),
            "easyocr" => Ok(Self::EasyOcr),
            "nemotron_parse" => Ok(Self::NemotronParse),
            "ndlocr_lite" => Ok(Self::NdlOcrLite),
            "granite_docling" => Ok(Self::GraniteDocling),
            "granite_vision" => Ok(Self::GraniteVision),
            "smoldocling" => Ok(Self::SmolDocling),
            "vlm_api" => Ok(Self::VlmApi),
            "hybrid" => Ok(Self::Hybrid),
            "ocrmac" => Ok(Self::OcrMac),
            other => Err(format!(
                "unknown OCR engine `{other}`, expected tesseract | tesseract_best | tesserocr | easyocr | nemotron_parse | ndlocr_lite | granite_docling | granite_vision | smoldocling | vlm_api | hybrid | ocrmac"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoclingTableMode {
    Fast,
    Accurate,
}

impl DoclingTableMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Accurate => "accurate",
        }
    }
}

impl FromStr for DoclingTableMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "accurate" => Ok(Self::Accurate),
            other => Err(format!(
                "unknown table mode `{other}`, expected fast | accurate"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkingConfig {
    max_chunk_chars: usize,
    chunk_overlap_chars: usize,
}

#[derive(Clone)]
pub struct DoclingVlmApiConfig {
    pub url: Url,
    pub api_key: Option<SecretString>,
    pub model: NonEmptyString,
    pub prompt: Option<String>,
    pub custom_provider: bool,
    pub extra_headers: HeaderMap,
}

impl fmt::Debug for DoclingVlmApiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DoclingVlmApiConfig")
            .field("url", &self.url.as_str())
            .field("api_key", &self.api_key)
            .field("model", &self.model)
            .field("prompt", &self.prompt)
            .field("custom_provider", &self.custom_provider)
            .field("extra_headers", &extra_header_names(&self.extra_headers))
            .finish()
    }
}

pub const DEFAULT_DOCLING_PAGE_BATCH_SIZE: usize = 12;

#[derive(Debug, Clone)]
pub struct DoclingServeConfig {
    pub base_url: Url,
    pub api_key: Option<SecretString>,
    pub connect_timeout: Duration,
    pub timeout: Duration,
    pub do_ocr: bool,
    pub ocr_engine: DoclingOcrEngine,
    pub ocr_lang: Vec<String>,
    pub do_table_structure: bool,
    pub table_mode: DoclingTableMode,
    pub images_scale: Option<f32>,
    pub hybrid_min_conf: Option<f32>,
    pub page_batch_size: usize,
    pub vlm_api: Option<DoclingVlmApiConfig>,
    pub max_chunk_chars: usize,
    pub chunk_overlap_chars: usize,
}

#[derive(Debug, Clone)]
pub enum ParserConfig {
    Native {
        max_chunk_chars: usize,
        chunk_overlap_chars: usize,
    },
    DoclingServe(Box<DoclingServeConfig>),
}

impl ParserConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Native { .. } => "native",
            Self::DoclingServe(_) => "docling_serve",
        }
    }

    pub fn max_chunk_chars(&self) -> usize {
        match self {
            Self::Native {
                max_chunk_chars, ..
            } => *max_chunk_chars,
            Self::DoclingServe(cfg) => cfg.max_chunk_chars,
        }
    }

    pub fn chunk_overlap_chars(&self) -> usize {
        match self {
            Self::Native {
                chunk_overlap_chars,
                ..
            } => *chunk_overlap_chars,
            Self::DoclingServe(cfg) => cfg.chunk_overlap_chars,
        }
    }
}

#[derive(Clone)]
pub struct OpenAiLlmConfig {
    pub custom_provider: bool,
    pub base_url: Url,
    pub api_key: Option<SecretString>,
    pub model: NonEmptyString,
    pub temperature: f32,
    pub connect_timeout: Duration,
    pub timeout: Duration,
    pub extra_headers: HeaderMap,
}

impl fmt::Debug for OpenAiLlmConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiLlmConfig")
            .field("custom_provider", &self.custom_provider)
            .field("base_url", &self.base_url.as_str())
            .field("api_key", &self.api_key)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("connect_timeout", &self.connect_timeout)
            .field("timeout", &self.timeout)
            .field("extra_headers", &extra_header_names(&self.extra_headers))
            .finish()
    }
}

#[derive(Debug, Clone)]
pub enum LlmConfig {
    OpenAiCompatible(OpenAiLlmConfig),
}

impl LlmConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::OpenAiCompatible(config) if config.custom_provider => "custom_provider",
            Self::OpenAiCompatible(_) => "openai_compatible",
        }
    }
}

#[derive(Clone)]
pub struct OpenAiEmbeddingConfig {
    pub custom_provider: bool,
    pub base_url: Url,
    pub api_key: Option<SecretString>,
    pub model: NonEmptyString,
    pub dim: NonZeroUsize,
    pub batch_size: NonZeroUsize,
    pub connect_timeout: Duration,
    pub timeout: Duration,
    pub send_dimensions: bool,
    pub extra_headers: HeaderMap,
}

impl fmt::Debug for OpenAiEmbeddingConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiEmbeddingConfig")
            .field("custom_provider", &self.custom_provider)
            .field("base_url", &self.base_url.as_str())
            .field("api_key", &self.api_key)
            .field("model", &self.model)
            .field("dim", &self.dim)
            .field("batch_size", &self.batch_size)
            .field("connect_timeout", &self.connect_timeout)
            .field("timeout", &self.timeout)
            .field("send_dimensions", &self.send_dimensions)
            .field("extra_headers", &extra_header_names(&self.extra_headers))
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct LocalEmbeddingConfig {
    pub model: NonEmptyString,
    pub dim: NonZeroUsize,
    pub batch_size: NonZeroUsize,
    pub cache_dir: Option<PathBuf>,
}

// Built once per startup or settings change, so the HeaderMap-sized variant costs nothing to box away.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum EmbeddingConfig {
    OpenAiCompatible(OpenAiEmbeddingConfig),
    Local(LocalEmbeddingConfig),
}

impl EmbeddingConfig {
    pub fn dim(&self) -> NonZeroUsize {
        match self {
            Self::OpenAiCompatible(config) => config.dim,
            Self::Local(config) => config.dim,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::OpenAiCompatible(config) if config.custom_provider => "custom_provider",
            Self::OpenAiCompatible(_) => "openai_compatible",
            Self::Local(_) => "local",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseConfig {
    CjkNgram,
    CjkJieba,
}

impl SparseConfig {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CjkNgram => "cjk_ngram",
            Self::CjkJieba => "cjk_jieba",
        }
    }
}

#[derive(Clone)]
pub struct CustomApiRerankerConfig {
    pub custom_provider: bool,
    pub base_url: Url,
    pub api_key: Option<SecretString>,
    pub model: NonEmptyString,
    pub connect_timeout: Duration,
    pub timeout: Duration,
    pub default_score_threshold: f32,
    pub extra_headers: HeaderMap,
}

impl fmt::Debug for CustomApiRerankerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomApiRerankerConfig")
            .field("custom_provider", &self.custom_provider)
            .field("base_url", &self.base_url.as_str())
            .field("api_key", &self.api_key)
            .field("model", &self.model)
            .field("connect_timeout", &self.connect_timeout)
            .field("timeout", &self.timeout)
            .field("default_score_threshold", &self.default_score_threshold)
            .field("extra_headers", &extra_header_names(&self.extra_headers))
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct LocalRerankerConfig {
    pub model: NonEmptyString,
    pub cache_dir: Option<PathBuf>,
    pub default_score_threshold: f32,
}

#[derive(Debug, Clone)]
pub enum RerankerConfig {
    CustomApi(CustomApiRerankerConfig),
    Local(LocalRerankerConfig),
    None { default_score_threshold: f32 },
}

impl RerankerConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::CustomApi(config) if config.custom_provider => "custom_provider",
            Self::CustomApi(_) => "custom_api",
            Self::Local(_) => "local",
            Self::None { .. } => "none",
        }
    }

    pub fn default_score_threshold(&self) -> f32 {
        match self {
            Self::CustomApi(config) => config.default_score_threshold,
            Self::Local(config) => config.default_score_threshold,
            Self::None {
                default_score_threshold,
            } => *default_score_threshold,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QdrantConfig {
    pub url: Url,
    pub api_key: Option<SecretString>,
    pub collection: NonEmptyString,
    pub connect_timeout: Duration,
    pub timeout: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimitsConfig {
    pub max_concurrent_ingest: NonZeroUsize,
    pub max_upload_bytes: NonZeroUsize,
    pub rate_limit_rps: u32,
    pub rate_limit_burst: u32,
    pub query_embed_cache_capacity: usize,
    pub query_embed_cache_ttl: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResilienceConfig {
    pub circuit_breaker_failure_threshold: NonZeroU32,
    pub circuit_breaker_cooldown: Duration,
    pub http_max_retries: u32,
    pub http_retry_base_delay: Duration,
    pub http_retry_max_delay: Duration,
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub bind_addr: SocketAddr,
    pub compute_device: ComputeDevice,
    pub parser: ParserConfig,
    pub llm: LlmConfig,
    pub embedding: EmbeddingConfig,
    pub sparse: SparseConfig,
    pub reranker: RerankerConfig,
    pub qdrant: QdrantConfig,
    pub limits: LimitsConfig,
    pub resilience: ResilienceConfig,
    pub document_store_dir: Option<PathBuf>,
}

impl AppConfig {
    pub fn from_env() -> Result<Self, AppError> {
        let vars: HashMap<String, String> = std::env::vars_os()
            .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
            .collect();
        Self::from_map(&vars)
    }

    pub fn from_map(vars: &HashMap<String, String>) -> Result<Self, AppError> {
        let env = Vars(vars);
        Ok(Self {
            bind_addr: env.parse_or(
                "BIND_ADDR",
                DEFAULT_BIND_ADDR.parse().map_err(|e| {
                    AppError::Config(format!("default bind address is invalid: {e}"))
                })?,
            )?,
            compute_device: env.parse_or("COMPUTE_DEVICE", ComputeDevice::Auto)?,
            parser: parse_parser(&env)?,
            llm: parse_llm(&env)?,
            embedding: parse_embedding(&env)?,
            sparse: parse_sparse(&env)?,
            reranker: parse_reranker(&env)?,
            qdrant: parse_qdrant(&env)?,
            limits: parse_limits(&env)?,
            resilience: parse_resilience(&env)?,
            document_store_dir: env.get("DOCUMENT_STORE_DIR").map(PathBuf::from),
        })
    }

    pub fn uses_local_models(&self) -> bool {
        matches!(self.embedding, EmbeddingConfig::Local(_))
            || matches!(self.reranker, RerankerConfig::Local(_))
    }

    pub fn resolve_device(&self, probe: &DeviceProbe) -> Result<ResolvedDevice, AppError> {
        resolve_device(self.compute_device, probe)
    }
}

struct Vars<'a>(&'a HashMap<String, String>);

impl Vars<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0
            .get(key)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
    }

    fn required(&self, key: &str) -> Result<&str, AppError> {
        self.get(key)
            .ok_or_else(|| AppError::Config(format!("{key} is required but missing or blank")))
    }

    fn parse<T>(&self, key: &str) -> Result<Option<T>, AppError>
    where
        T: FromStr,
        T::Err: fmt::Display,
    {
        self.get(key)
            .map(|raw| {
                raw.parse::<T>()
                    .map_err(|e| AppError::Config(format!("{key}={raw:?} is invalid: {e}")))
            })
            .transpose()
    }

    fn parse_or<T>(&self, key: &str, default: T) -> Result<T, AppError>
    where
        T: FromStr,
        T::Err: fmt::Display,
    {
        Ok(self.parse(key)?.unwrap_or(default))
    }

    fn non_empty(&self, key: &str) -> Result<NonEmptyString, AppError> {
        NonEmptyString::new(self.required(key)?)
            .ok_or_else(|| AppError::Config(format!("{key} is required but missing or blank")))
    }

    fn model(&self, key: &str) -> Result<NonEmptyString, AppError> {
        let model = self.non_empty(key)?;
        ensure_allowed_origin(key, model.as_str())?;
        Ok(model)
    }

    fn url(&self, key: &str) -> Result<Url, AppError> {
        let raw = self.required(key)?;
        let url = Url::parse(raw)
            .map_err(|e| AppError::Config(format!("{key}={raw:?} is not a valid URL: {e}")))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(AppError::Config(format!(
                "{key}={raw:?} must use the http or https scheme"
            )));
        }
        Ok(url)
    }

    fn secret(&self, key: &str) -> Option<SecretString> {
        self.get(key)
            .map(|value| SecretString::from(value.to_owned()))
    }

    fn required_secret(&self, key: &str) -> Result<SecretString, AppError> {
        self.required(key)
            .map(|value| SecretString::from(value.to_owned()))
    }

    fn flag(&self, key: &str, default: bool) -> Result<bool, AppError> {
        match self.get(key).map(str::to_ascii_lowercase).as_deref() {
            None => Ok(default),
            Some("true" | "1" | "yes" | "on") => Ok(true),
            Some("false" | "0" | "no" | "off") => Ok(false),
            Some(other) => Err(AppError::Config(format!(
                "{key}={other:?} is invalid: expected true or false"
            ))),
        }
    }

    fn secs(&self, key: &str, default: u64) -> Result<Duration, AppError> {
        let secs: u64 = self.parse_or(key, default)?;
        if secs == 0 {
            return Err(AppError::Config(format!("{key} must be greater than 0")));
        }
        Ok(Duration::from_secs(secs))
    }

    fn non_zero(&self, key: &str, default: usize) -> Result<NonZeroUsize, AppError> {
        let value: usize = self.parse_or(key, default)?;
        NonZeroUsize::new(value)
            .ok_or_else(|| AppError::Config(format!("{key} must be greater than 0")))
    }

    fn required_non_zero(&self, key: &str) -> Result<NonZeroUsize, AppError> {
        let raw = self.required(key)?;
        let value: i64 = raw
            .parse()
            .map_err(|e| AppError::Config(format!("{key}={raw:?} is invalid: {e}")))?;
        usize::try_from(value)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| AppError::Config(format!("{key} must be greater than 0, got {value}")))
    }

    fn score_threshold(&self, key: &str, default: f32) -> Result<f32, AppError> {
        let value: f32 = self.parse_or(key, default)?;
        if !value.is_finite() {
            return Err(AppError::Config(format!("{key} must be a finite number")));
        }
        Ok(value)
    }

    fn provider(&self, key: &str, default: &'static str) -> String {
        self.get(key).unwrap_or(default).to_ascii_lowercase()
    }

    fn unknown_provider(&self, key: &str, value: &str, expected: &str) -> AppError {
        AppError::Config(format!(
            "{key}={value:?} is unsupported, expected {expected}"
        ))
    }
}

fn parse_chunking(env: &Vars<'_>) -> Result<ChunkingConfig, AppError> {
    let max_chunk_chars = env.non_zero("PARSER_MAX_CHUNK_CHARS", 1200)?.get();
    let chunk_overlap_chars: usize = env.parse_or("PARSER_CHUNK_OVERLAP_CHARS", 150)?;
    if chunk_overlap_chars >= max_chunk_chars {
        return Err(AppError::Config(format!(
            "PARSER_CHUNK_OVERLAP_CHARS ({chunk_overlap_chars}) must be smaller than PARSER_MAX_CHUNK_CHARS ({max_chunk_chars})"
        )));
    }
    Ok(ChunkingConfig {
        max_chunk_chars,
        chunk_overlap_chars,
    })
}

fn parse_parser(env: &Vars<'_>) -> Result<ParserConfig, AppError> {
    let chunking = parse_chunking(env)?;
    match env.provider("PARSER_PROVIDER", "native").as_str() {
        "native" => Ok(ParserConfig::Native {
            max_chunk_chars: chunking.max_chunk_chars,
            chunk_overlap_chars: chunking.chunk_overlap_chars,
        }),
        "docling_serve" => {
            let do_ocr = env.flag("DOCLING_DO_OCR", true)?;
            let ocr_engine = env.parse_or("DOCLING_OCR_ENGINE", DoclingOcrEngine::Tesseract)?;
            let images_scale: Option<f32> = env.parse("DOCLING_IMAGES_SCALE")?;
            if let Some(scale) = images_scale
                && (!scale.is_finite() || scale <= 0.0 || scale > 4.0)
            {
                return Err(AppError::Config(format!(
                    "DOCLING_IMAGES_SCALE must be finite within (0.0, 4.0], got {scale}"
                )));
            }
            let hybrid_min_conf: Option<f32> = env.parse("DOCLING_HYBRID_MIN_CONF")?;
            if let Some(conf) = hybrid_min_conf
                && (!conf.is_finite() || !(0.0..=1.0).contains(&conf))
            {
                return Err(AppError::Config(format!(
                    "DOCLING_HYBRID_MIN_CONF must be finite within 0.0..=1.0, got {conf}"
                )));
            }
            let page_batch_size: usize = env
                .parse("DOCLING_PAGE_BATCH_SIZE")?
                .unwrap_or(DEFAULT_DOCLING_PAGE_BATCH_SIZE);
            let vlm_api = parse_docling_vlm_api(env, ocr_engine, do_ocr)?;
            Ok(ParserConfig::DoclingServe(Box::new(DoclingServeConfig {
                base_url: env.url("DOCLING_SERVE_URL")?,
                api_key: env.secret("DOCLING_SERVE_API_KEY"),
                connect_timeout: env
                    .secs("DOCLING_CONNECT_TIMEOUT_SECS", DEFAULT_CONNECT_TIMEOUT_SECS)?,
                timeout: env.secs("DOCLING_TIMEOUT_SECS", 300)?,
                do_ocr,
                ocr_engine,
                ocr_lang: env
                    .get("DOCLING_OCR_LANG")
                    .map(|raw| {
                        raw.split(',')
                            .map(str::trim)
                            .filter(|lang| !lang.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default(),
                do_table_structure: env.flag("DOCLING_DO_TABLE_STRUCTURE", true)?,
                table_mode: env.parse_or("DOCLING_TABLE_MODE", DoclingTableMode::Accurate)?,
                images_scale,
                hybrid_min_conf,
                page_batch_size,
                vlm_api,
                max_chunk_chars: chunking.max_chunk_chars,
                chunk_overlap_chars: chunking.chunk_overlap_chars,
            })))
        }
        other => Err(env.unknown_provider("PARSER_PROVIDER", other, "native | docling_serve")),
    }
}

fn parse_docling_vlm_api(
    env: &Vars<'_>,
    engine: DoclingOcrEngine,
    do_ocr: bool,
) -> Result<Option<DoclingVlmApiConfig>, AppError> {
    let custom_provider = env.flag("DOCLING_VLM_CUSTOM_PROVIDER", false)?;
    let extra_headers = parse_extra_headers_env(env, "DOCLING_VLM_EXTRA_HEADERS")?;
    let has_any = env.get("DOCLING_VLM_API_URL").is_some()
        || env.get("DOCLING_VLM_API_MODEL").is_some()
        || env.get("DOCLING_VLM_API_KEY").is_some()
        || env.get("DOCLING_VLM_PROMPT").is_some()
        || custom_provider
        || !extra_headers.is_empty();
    if !engine.uses_vlm_api() && !has_any {
        return Ok(None);
    }
    let parse_vlm_model = || {
        if custom_provider {
            env.non_empty("DOCLING_VLM_API_MODEL")
        } else {
            env.model("DOCLING_VLM_API_MODEL")
        }
    };
    if engine.uses_vlm_api() && do_ocr {
        let url = env.url("DOCLING_VLM_API_URL")?;
        let model = parse_vlm_model()?;
        return Ok(Some(DoclingVlmApiConfig {
            url,
            api_key: env.secret("DOCLING_VLM_API_KEY"),
            model,
            prompt: env.get("DOCLING_VLM_PROMPT").map(str::to_owned),
            custom_provider,
            extra_headers,
        }));
    }
    if let (Some(_), Some(_)) = (
        env.get("DOCLING_VLM_API_URL"),
        env.get("DOCLING_VLM_API_MODEL"),
    ) {
        let url = env.url("DOCLING_VLM_API_URL")?;
        let model = parse_vlm_model()?;
        return Ok(Some(DoclingVlmApiConfig {
            url,
            api_key: env.secret("DOCLING_VLM_API_KEY"),
            model,
            prompt: env.get("DOCLING_VLM_PROMPT").map(str::to_owned),
            custom_provider,
            extra_headers,
        }));
    }
    Ok(None)
}

fn parse_extra_headers_env(env: &Vars<'_>, variable: &str) -> Result<HeaderMap, AppError> {
    match env.get(variable) {
        Some(raw) => parse_extra_headers_json(variable, raw),
        None => Ok(HeaderMap::new()),
    }
}

fn parse_llm(env: &Vars<'_>) -> Result<LlmConfig, AppError> {
    let provider = env.provider("LLM_PROVIDER", "openai_compatible");
    let custom_provider = match provider.as_str() {
        "openai_compatible" => false,
        "custom_provider" => true,
        other => {
            return Err(env.unknown_provider(
                "LLM_PROVIDER",
                other,
                "openai_compatible | custom_provider",
            ));
        }
    };
    let temperature: f32 = env.parse_or("LLM_TEMPERATURE", 0.1)?;
    if !(0.0..=2.0).contains(&temperature) {
        return Err(AppError::Config(format!(
            "LLM_TEMPERATURE must be within 0.0..=2.0, got {temperature}"
        )));
    }
    let api_key = if custom_provider {
        env.secret("LLM_API_KEY")
    } else {
        Some(env.required_secret("LLM_API_KEY")?)
    };
    let model = if custom_provider {
        env.non_empty("LLM_MODEL")?
    } else {
        env.model("LLM_MODEL")?
    };
    Ok(LlmConfig::OpenAiCompatible(OpenAiLlmConfig {
        custom_provider,
        base_url: env.url("LLM_BASE_URL")?,
        api_key,
        model,
        temperature,
        connect_timeout: env.secs("LLM_CONNECT_TIMEOUT_SECS", DEFAULT_CONNECT_TIMEOUT_SECS)?,
        timeout: env.secs("LLM_TIMEOUT_SECS", 120)?,
        extra_headers: parse_extra_headers_env(env, "LLM_EXTRA_HEADERS")?,
    }))
}

fn parse_embedding(env: &Vars<'_>) -> Result<EmbeddingConfig, AppError> {
    match env
        .provider("EMBEDDING_PROVIDER", "openai_compatible")
        .as_str()
    {
        provider @ ("openai_compatible" | "custom_provider") => {
            let custom_provider = provider == "custom_provider";
            let api_key = if custom_provider {
                env.secret("EMBEDDING_API_KEY")
            } else {
                Some(env.required_secret("EMBEDDING_API_KEY")?)
            };
            let model = if custom_provider {
                env.non_empty("EMBEDDING_MODEL")?
            } else {
                env.model("EMBEDDING_MODEL")?
            };
            Ok(EmbeddingConfig::OpenAiCompatible(OpenAiEmbeddingConfig {
                custom_provider,
                base_url: env.url("EMBEDDING_BASE_URL")?,
                api_key,
                model,
                dim: env.required_non_zero("EMBEDDING_DIM")?,
                batch_size: env.non_zero("EMBEDDING_BATCH_SIZE", 32)?,
                connect_timeout: env.secs(
                    "EMBEDDING_CONNECT_TIMEOUT_SECS",
                    DEFAULT_CONNECT_TIMEOUT_SECS,
                )?,
                timeout: env.secs("EMBEDDING_TIMEOUT_SECS", 60)?,
                send_dimensions: env.flag("EMBEDDING_SEND_DIMENSIONS", false)?,
                extra_headers: parse_extra_headers_env(env, "EMBEDDING_EXTRA_HEADERS")?,
            }))
        }
        "local" => {
            if !cfg!(feature = "local-models") {
                return Err(AppError::Config(format!(
                    "EMBEDDING_PROVIDER=local is unavailable: {LOCAL_MODELS_HINT}"
                )));
            }
            Ok(EmbeddingConfig::Local(LocalEmbeddingConfig {
                model: env.model("EMBEDDING_MODEL")?,
                dim: env.required_non_zero("EMBEDDING_DIM")?,
                batch_size: env.non_zero("EMBEDDING_BATCH_SIZE", 32)?,
                cache_dir: env.get("EMBEDDING_CACHE_DIR").map(PathBuf::from),
            }))
        }
        other => Err(env.unknown_provider(
            "EMBEDDING_PROVIDER",
            other,
            "openai_compatible | custom_provider | local",
        )),
    }
}

fn parse_sparse(env: &Vars<'_>) -> Result<SparseConfig, AppError> {
    match env.provider("SPARSE_PROVIDER", "cjk_ngram").as_str() {
        "cjk_ngram" => Ok(SparseConfig::CjkNgram),
        "cjk_jieba" => Ok(SparseConfig::CjkJieba),
        other => Err(env.unknown_provider("SPARSE_PROVIDER", other, "cjk_ngram | cjk_jieba")),
    }
}

fn parse_reranker(env: &Vars<'_>) -> Result<RerankerConfig, AppError> {
    match env.provider("RERANKER_PROVIDER", "none").as_str() {
        provider @ ("custom_api" | "custom_provider") => {
            let custom_provider = provider == "custom_provider";
            let model = if custom_provider {
                env.non_empty("RERANKER_MODEL")?
            } else {
                env.model("RERANKER_MODEL")?
            };
            Ok(RerankerConfig::CustomApi(CustomApiRerankerConfig {
                custom_provider,
                base_url: env.url("RERANKER_BASE_URL")?,
                api_key: env.secret("RERANKER_API_KEY"),
                model,
                connect_timeout: env.secs(
                    "RERANKER_CONNECT_TIMEOUT_SECS",
                    DEFAULT_CONNECT_TIMEOUT_SECS,
                )?,
                timeout: env.secs("RERANKER_TIMEOUT_SECS", 30)?,
                default_score_threshold: env.score_threshold(
                    "RERANKER_SCORE_THRESHOLD",
                    CUSTOM_RERANKER_DEFAULT_THRESHOLD,
                )?,
                extra_headers: parse_extra_headers_env(env, "RERANKER_EXTRA_HEADERS")?,
            }))
        }
        "local" => {
            if !cfg!(feature = "local-models") {
                return Err(AppError::Config(format!(
                    "RERANKER_PROVIDER=local is unavailable: {LOCAL_MODELS_HINT}"
                )));
            }
            Ok(RerankerConfig::Local(LocalRerankerConfig {
                model: env.model("RERANKER_MODEL")?,
                cache_dir: env.get("RERANKER_CACHE_DIR").map(PathBuf::from),
                default_score_threshold: env.score_threshold(
                    "RERANKER_SCORE_THRESHOLD",
                    CUSTOM_RERANKER_DEFAULT_THRESHOLD,
                )?,
            }))
        }
        "none" => Ok(RerankerConfig::None {
            default_score_threshold: env
                .score_threshold("RERANKER_SCORE_THRESHOLD", NONE_RERANKER_DEFAULT_THRESHOLD)?,
        }),
        other => Err(env.unknown_provider(
            "RERANKER_PROVIDER",
            other,
            "custom_api | custom_provider | local | none",
        )),
    }
}

fn parse_qdrant(env: &Vars<'_>) -> Result<QdrantConfig, AppError> {
    let collection = env
        .get("QDRANT_COLLECTION")
        .unwrap_or(DEFAULT_QDRANT_COLLECTION);
    Ok(QdrantConfig {
        url: env.url("QDRANT_URL")?,
        api_key: env.secret("QDRANT_API_KEY"),
        collection: NonEmptyString::new(collection)
            .ok_or_else(|| AppError::Config("QDRANT_COLLECTION must not be blank".to_owned()))?,
        connect_timeout: env.secs("QDRANT_CONNECT_TIMEOUT_SECS", DEFAULT_CONNECT_TIMEOUT_SECS)?,
        timeout: env.secs("QDRANT_TIMEOUT_SECS", 30)?,
    })
}

fn parse_limits(env: &Vars<'_>) -> Result<LimitsConfig, AppError> {
    let rate_limit_rps: u32 = env.parse_or("RATE_LIMIT_RPS", 0)?;
    let rate_limit_burst: u32 = env.parse_or("RATE_LIMIT_BURST", rate_limit_rps)?;
    if rate_limit_rps > 0 && rate_limit_burst == 0 {
        return Err(AppError::Config(
            "RATE_LIMIT_BURST must be greater than 0 when RATE_LIMIT_RPS is enabled".to_owned(),
        ));
    }
    Ok(LimitsConfig {
        max_concurrent_ingest: env.non_zero("MAX_CONCURRENT_INGEST", 4)?,
        max_upload_bytes: env.non_zero("MAX_UPLOAD_BYTES", 52_428_800)?,
        rate_limit_rps,
        rate_limit_burst,
        query_embed_cache_capacity: env.parse_or("QUERY_EMBED_CACHE_CAPACITY", 512)?,
        query_embed_cache_ttl: env.secs("QUERY_EMBED_CACHE_TTL_SECS", 300)?,
    })
}

fn parse_resilience(env: &Vars<'_>) -> Result<ResilienceConfig, AppError> {
    let threshold: u32 = env.parse_or("CIRCUIT_BREAKER_FAILURE_THRESHOLD", 5)?;
    let base_delay_ms: u64 = env.parse_or("HTTP_RETRY_BASE_DELAY_MS", 200)?;
    let max_delay_ms: u64 = env.parse_or("HTTP_RETRY_MAX_DELAY_MS", 5_000)?;
    if max_delay_ms < base_delay_ms {
        return Err(AppError::Config(format!(
            "HTTP_RETRY_MAX_DELAY_MS ({max_delay_ms}) must not be smaller than HTTP_RETRY_BASE_DELAY_MS ({base_delay_ms})"
        )));
    }
    Ok(ResilienceConfig {
        circuit_breaker_failure_threshold: NonZeroU32::new(threshold).ok_or_else(|| {
            AppError::Config("CIRCUIT_BREAKER_FAILURE_THRESHOLD must be greater than 0".to_owned())
        })?,
        circuit_breaker_cooldown: env.secs("CIRCUIT_BREAKER_COOLDOWN_SECS", 30)?,
        http_max_retries: env.parse_or("HTTP_MAX_RETRIES", 2)?,
        http_retry_base_delay: Duration::from_millis(base_delay_ms),
        http_retry_max_delay: Duration::from_millis(max_delay_ms),
    })
}
