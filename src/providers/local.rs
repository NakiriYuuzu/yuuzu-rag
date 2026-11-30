use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use fastembed::{
    AutoDevicePolicy, EmbeddingModel, ExecutionProviderDispatch, InitOptionsUserDefined,
    OnnxSource, Pooling, QuantizationMode, RerankInitOptions, RerankInitOptionsUserDefined,
    RerankerModel, TextEmbedding, TextInitOptions, TextRerank, TokenizerFiles,
    UserDefinedEmbeddingModel, UserDefinedRerankingModel,
};
use hf_hub::api::sync::ApiBuilder;

use crate::config::{LocalEmbeddingConfig, LocalRerankerConfig, ResolvedDevice};
use crate::error::AppError;

use super::{DenseEmbedder, RerankCandidate, RerankHit, Reranker};

const CPU_RERANK_BATCH: usize = 16;
const GPU_RERANK_BATCH: usize = 16;
const DEFAULT_CACHE_DIR: &str = ".fastembed_cache";

#[derive(Debug, Clone)]
struct CpuShard {
    intra_threads: usize,
    lead_cpu: Option<usize>,
    worker_affinities: Option<String>,
    allow_spinning: bool,
}

#[derive(Debug, Clone)]
struct CpuPlan {
    shards: Vec<CpuShard>,
}

impl CpuPlan {
    fn detect() -> Self {
        disable_windows_eco_qos();
        let cores = detect_physical_p_cores();
        Self::from_cores(&cores)
    }

    fn from_cores(cores: &[usize]) -> Self {
        if cores.len() >= 6 {
            let mid = cores.len() / 2;
            let first = &cores[..mid.min(8)];
            let second = &cores[mid..(mid + 8).min(cores.len())];
            let shards = vec![
                Self::shard_from_cores(first),
                Self::shard_from_cores(second),
            ];
            return Self { shards };
        }
        if !cores.is_empty() {
            return Self {
                shards: vec![Self::shard_from_cores(cores)],
            };
        }
        let logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        let intra = (logical / 2).clamp(2, 8);
        Self {
            shards: vec![CpuShard {
                intra_threads: intra,
                lead_cpu: None,
                worker_affinities: None,
                allow_spinning: false,
            }],
        }
    }

    fn shard_from_cores(cores: &[usize]) -> CpuShard {
        let intra = cores.len().max(1);
        let lead_cpu = cores.first().copied();
        // ORT expects (intra - 1) 1-based logical processor IDs for its worker
        // threads; thread 0 is the caller thread pinned to `lead_cpu`.
        let worker_affinities = (cores.len() > 1).then(|| {
            cores[1..]
                .iter()
                .map(|cpu| (cpu + 1).to_string())
                .collect::<Vec<_>>()
                .join(";")
        });
        let allow_spinning = worker_affinities.is_some();
        CpuShard {
            intra_threads: intra,
            lead_cpu,
            worker_affinities,
            allow_spinning,
        }
    }
}

#[cfg(target_os = "windows")]
fn disable_windows_eco_qos() {
    static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        #[repr(C)]
        struct ProcessPowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        const PROCESS_POWER_THROTTLING: u32 = 4;
        const CURRENT_VERSION: u32 = 1;
        const EXECUTION_SPEED: u32 = 1;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetProcessInformation(
                h_process: *mut std::ffi::c_void,
                class: u32,
                info: *const std::ffi::c_void,
                size: u32,
            ) -> i32;
        }
        let state = ProcessPowerThrottlingState {
            version: CURRENT_VERSION,
            control_mask: EXECUTION_SPEED,
            state_mask: 0,
        };
        unsafe {
            let _ = SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                (&state as *const ProcessPowerThrottlingState).cast(),
                std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            );
        }
    });
}

#[cfg(not(target_os = "windows"))]
fn disable_windows_eco_qos() {}

#[cfg(target_os = "windows")]
fn detect_physical_p_cores() -> Vec<usize> {
    const RELATION_PROCESSOR_CORE: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }

    let mut len: u32 = 0;
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u8; len as usize];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
    };
    if ok == 0 {
        return Vec::new();
    }
    let total = (len as usize).min(buf.len());
    let mut offset = 0usize;
    let mut cores: Vec<(u8, usize)> = Vec::new();
    let ptr_size = std::mem::size_of::<usize>();
    while offset + 32 + ptr_size + 2 <= total {
        let relationship = u32::from_ne_bytes(buf[offset..offset + 4].try_into().unwrap());
        let size = u32::from_ne_bytes(buf[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if size < 32 + ptr_size + 2 || offset + size > total {
            break;
        }
        if relationship == RELATION_PROCESSOR_CORE {
            let efficiency = buf[offset + 9];
            let group_count = u16::from_ne_bytes(buf[offset + 30..offset + 32].try_into().unwrap());
            if group_count >= 1 {
                let mask = usize::from_ne_bytes(
                    buf[offset + 32..offset + 32 + ptr_size].try_into().unwrap(),
                );
                let group = u16::from_ne_bytes(
                    buf[offset + 32 + ptr_size..offset + 32 + ptr_size + 2]
                        .try_into()
                        .unwrap(),
                );
                if group == 0 && mask != 0 {
                    cores.push((efficiency, mask.trailing_zeros() as usize));
                }
            }
        }
        offset += size;
    }
    let Some(max_eff) = cores.iter().map(|(eff, _)| *eff).max() else {
        return Vec::new();
    };
    let mut physical: Vec<usize> = cores
        .into_iter()
        .filter_map(|(eff, cpu)| (eff == max_eff).then_some(cpu))
        .collect();
    physical.sort_unstable();
    physical.dedup();
    physical
}

#[cfg(target_os = "linux")]
fn parse_linux_cpu_list(raw: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in raw.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (start.trim().parse::<usize>(), end.trim().parse::<usize>()) {
                cpus.extend(a..=b);
            }
        } else if let Ok(id) = part.parse::<usize>() {
            cpus.push(id);
        }
    }
    cpus
}

#[cfg(target_os = "linux")]
fn detect_physical_p_cores() -> Vec<usize> {
    let p_core_set: Option<std::collections::HashSet<usize>> =
        std::fs::read_to_string("/sys/devices/cpu_core/cpus")
            .ok()
            .map(|s| parse_linux_cpu_list(&s).into_iter().collect())
            .filter(|set: &std::collections::HashSet<usize>| !set.is_empty());
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .map(|s| parse_linux_cpu_list(&s))
        .unwrap_or_default();
    let mut physical = Vec::new();
    for cpu in online {
        if let Some(ref pset) = p_core_set
            && !pset.contains(&cpu)
        {
            continue;
        }
        let siblings_path =
            format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let leader = std::fs::read_to_string(siblings_path)
            .ok()
            .and_then(|s| parse_linux_cpu_list(&s).into_iter().min())
            .unwrap_or(cpu);
        physical.push(leader);
    }
    physical.sort_unstable();
    physical.dedup();
    physical
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn detect_physical_p_cores() -> Vec<usize> {
    Vec::new()
}

struct ThreadPinGuard {
    #[cfg(target_os = "windows")]
    previous_mask: usize,
}

impl ThreadPinGuard {
    #[cfg(target_os = "windows")]
    fn pin(cpu: Option<usize>) -> Self {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadAffinityMask(h_thread: *mut std::ffi::c_void, mask: usize) -> usize;
        }
        let previous_mask = match cpu {
            Some(idx) if idx < usize::BITS as usize => unsafe {
                SetThreadAffinityMask(GetCurrentThread(), 1usize << idx)
            },
            _ => 0,
        };
        Self { previous_mask }
    }

    #[cfg(not(target_os = "windows"))]
    fn pin(_cpu: Option<usize>) -> Self {
        Self {}
    }
}

impl Drop for ThreadPinGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        if self.previous_mask != 0 {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetCurrentThread() -> *mut std::ffi::c_void;
                fn SetThreadAffinityMask(h_thread: *mut std::ffi::c_void, mask: usize) -> usize;
            }
            unsafe {
                let _ = SetThreadAffinityMask(GetCurrentThread(), self.previous_mask);
            }
        }
    }
}

fn device_policy(device: ResolvedDevice) -> AutoDevicePolicy {
    match device {
        ResolvedDevice::Cpu => AutoDevicePolicy::PreferCPU,
        ResolvedDevice::Cuda | ResolvedDevice::Mps => AutoDevicePolicy::PreferGPU,
    }
}

fn gpu_execution_providers(device: ResolvedDevice) -> Vec<ExecutionProviderDispatch> {
    match device {
        ResolvedDevice::Cpu => Vec::new(),
        ResolvedDevice::Cuda => {
            #[cfg(feature = "local-cuda")]
            {
                vec![
                    ort::ep::CUDA::default()
                        .with_tf32(true)
                        .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                        .build()
                        .error_on_failure(),
                ]
            }
            #[cfg(all(not(feature = "local-cuda"), feature = "local-directml"))]
            {
                vec![
                    ort::ep::DirectML::default()
                        .with_performance_preference(
                            ort::ep::directml::PerformancePreference::HighPerformance,
                        )
                        .build()
                        .error_on_failure(),
                ]
            }
            #[cfg(not(any(feature = "local-cuda", feature = "local-directml")))]
            {
                Vec::new()
            }
        }
        ResolvedDevice::Mps => {
            #[cfg(feature = "local-mps")]
            {
                vec![ort::ep::CoreML::default().build().error_on_failure()]
            }
            #[cfg(not(feature = "local-mps"))]
            {
                Vec::new()
            }
        }
    }
}

fn runtime_error(provider: &'static str, error: impl std::fmt::Display) -> AppError {
    AppError::Internal(format!("{provider} inference failed: {error}"))
}

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

fn resolve_cache_dir(configured: Option<&PathBuf>) -> PathBuf {
    if let Some(dir) = configured {
        return dir.clone();
    }
    if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        return PathBuf::from(hf_home);
    }
    if let Ok(fastembed_dir) = std::env::var("FASTEMBED_CACHE_DIR")
        && !fastembed_dir.trim().is_empty()
    {
        return PathBuf::from(fastembed_dir);
    }
    PathBuf::from(DEFAULT_CACHE_DIR)
}

fn hf_get_files(
    repo_id: &str,
    cache_dir: &Path,
    onnx_file: &str,
) -> Result<(PathBuf, TokenizerFiles), String> {
    let cache = hf_hub::Cache::new(cache_dir.to_path_buf());
    let mut builder = ApiBuilder::from_cache(cache).with_progress(false);
    if let Ok(endpoint) = std::env::var("HF_ENDPOINT") {
        let trimmed = endpoint.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            builder = builder.with_endpoint(trimmed.to_owned());
        }
    }
    if let Ok(token) = std::env::var("HF_TOKEN") {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            builder = builder.with_token(Some(trimmed.to_owned()));
        }
    }
    let api = builder.build().map_err(|e| e.to_string())?;
    let repo = api.model(repo_id.to_owned());
    let onnx_path = repo.get(onnx_file).map_err(|e| e.to_string())?;
    let read_tok = |name: &str| -> Result<Vec<u8>, String> {
        let path = repo.get(name).map_err(|e| e.to_string())?;
        std::fs::read(&path).map_err(|e| format!("{name}: {e}"))
    };
    let tokenizer_files = TokenizerFiles {
        tokenizer_file: read_tok("tokenizer.json")?,
        config_file: read_tok("config.json")?,
        special_tokens_map_file: read_tok("special_tokens_map.json")?,
        tokenizer_config_file: read_tok("tokenizer_config.json")?,
    };
    Ok((onnx_path, tokenizer_files))
}

fn cpu_quantized_embedding_file(model: &EmbeddingModel) -> Option<&'static str> {
    match model {
        EmbeddingModel::ParaphraseMLMpnetBaseV2 => Some("onnx/model_quantized.onnx"),
        _ => None,
    }
}

fn cpu_quantized_reranker_file(model: &RerankerModel) -> Option<&'static str> {
    match model {
        RerankerModel::JINARerankerV2BaseMultilingual | RerankerModel::JINARerankerV1TurboEn => {
            Some("onnx/model_quantized.onnx")
        }
        _ => None,
    }
}

struct EmbedWorker {
    engine: Mutex<TextEmbedding>,
    lead_cpu: Option<usize>,
}

pub struct LocalDenseEmbedder {
    workers: Arc<Vec<EmbedWorker>>,
    next_worker: AtomicUsize,
    dim: usize,
    batch_size: usize,
    is_gpu: bool,
}

impl LocalDenseEmbedder {
    pub fn new(config: &LocalEmbeddingConfig, device: ResolvedDevice) -> Result<Self, AppError> {
        let model: EmbeddingModel = config.model.as_str().parse().map_err(|e: String| {
            AppError::Config(format!("EMBEDDING_MODEL is not a fastembed model: {e}"))
        })?;
        let eps = gpu_execution_providers(device);
        let is_gpu = !eps.is_empty();
        if is_gpu {
            let mut options = TextInitOptions::new(model).with_execution_providers(eps);
            if let Some(dir) = &config.cache_dir {
                options = options.with_cache_dir(dir.clone());
            }
            let engine = TextEmbedding::try_new(options)
                .map_err(|e| AppError::Config(format!("cannot load local embedding model: {e}")))?;
            return Ok(Self {
                workers: Arc::new(vec![EmbedWorker {
                    engine: Mutex::new(engine),
                    lead_cpu: None,
                }]),
                next_worker: AtomicUsize::new(0),
                dim: config.dim.get(),
                batch_size: config.batch_size.get(),
                is_gpu: true,
            });
        }

        let cache_dir = resolve_cache_dir(config.cache_dir.as_ref());
        let quantized_payload: Option<(Vec<u8>, TokenizerFiles, Option<Pooling>)> = if let Some(
            qfile,
        ) =
            cpu_quantized_embedding_file(&model)
            && let Ok(info) = TextEmbedding::get_model_info(&model)
        {
            match hf_get_files(&info.model_code, &cache_dir, qfile) {
                Ok((path, tok)) => match std::fs::read(&path) {
                    Ok(bytes) => {
                        let pooling = TextEmbedding::get_default_pooling_method(&model);
                        Some((bytes, tok, pooling))
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "failed to read quantized embedding ONNX; falling back to FP32");
                        None
                    }
                },
                Err(err) => {
                    tracing::warn!(error = %err, "quantized CPU embedding unavailable; falling back to FP32");
                    None
                }
            }
        } else {
            None
        };
        let plan = CpuPlan::detect();
        if quantized_payload.is_some() {
            tracing::info!(
                model = %config.model,
                shards = plan.shards.len(),
                intra_threads = plan.shards.first().map(|s| s.intra_threads).unwrap_or(0),
                "loaded INT8 quantized CPU embedding model"
            );
        }

        let mut workers = Vec::with_capacity(plan.shards.len());
        for shard in &plan.shards {
            let engine = if let Some((ref bytes, ref tok, ref pooling)) = quantized_payload {
                let mut ud = UserDefinedEmbeddingModel::new(bytes.clone(), tok.clone())
                    .with_quantization(QuantizationMode::Static);
                if let Some(p) = pooling.clone() {
                    ud = ud.with_pooling(p);
                }
                let mut opts = InitOptionsUserDefined::new()
                    .with_auto_device(device_policy(device))
                    .with_intra_threads(shard.intra_threads)
                    .with_session_config(
                        "session.intra_op.allow_spinning",
                        if shard.allow_spinning { "1" } else { "0" },
                    )
                    .with_session_config("session.inter_op.allow_spinning", "0")
                    .with_session_config("session.set_denormal_as_zero", "1");
                if let Some(ref aff) = shard.worker_affinities {
                    opts = opts.with_session_config("session.intra_op_thread_affinities", aff);
                }
                TextEmbedding::try_new_from_user_defined(ud, opts).map_err(|e| {
                    AppError::Config(format!("cannot load quantized local embedding model: {e}"))
                })?
            } else {
                let mut opts = TextInitOptions::new(model.clone())
                    .with_auto_device(device_policy(device))
                    .with_intra_threads(shard.intra_threads)
                    .with_session_config(
                        "session.intra_op.allow_spinning",
                        if shard.allow_spinning { "1" } else { "0" },
                    )
                    .with_session_config("session.inter_op.allow_spinning", "0")
                    .with_session_config("session.set_denormal_as_zero", "1");
                if let Some(ref aff) = shard.worker_affinities {
                    opts = opts.with_session_config("session.intra_op_thread_affinities", aff);
                }
                if let Some(dir) = &config.cache_dir {
                    opts = opts.with_cache_dir(dir.clone());
                }
                TextEmbedding::try_new(opts).map_err(|e| {
                    AppError::Config(format!("cannot load local embedding model: {e}"))
                })?
            };
            workers.push(EmbedWorker {
                engine: Mutex::new(engine),
                lead_cpu: shard.lead_cpu,
            });
        }
        Ok(Self {
            workers: Arc::new(workers),
            next_worker: AtomicUsize::new(0),
            dim: config.dim.get(),
            batch_size: config.batch_size.get(),
            is_gpu: false,
        })
    }

    fn pick_single_worker(&self) -> usize {
        for (idx, worker) in self.workers.iter().enumerate() {
            if worker.engine.try_lock().is_ok() {
                return idx;
            }
        }
        self.next_worker.fetch_add(1, Ordering::Relaxed) % self.workers.len()
    }
}

#[async_trait]
impl DenseEmbedder for LocalDenseEmbedder {
    fn kind(&self) -> &'static str {
        "local"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, AppError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let workers = Arc::clone(&self.workers);
        // Sort by byte length before batching so each batch pads only to its
        // own longest sequence rather than the corpus maximum, cutting O(L^2)
        // attention padding without altering any embedding value.
        let (order, sorted): (Vec<usize>, Vec<String>) = if texts.len() > 2 {
            let mut order: Vec<usize> = (0..texts.len()).collect();
            order.sort_unstable_by_key(|&i| texts[i].len());
            let sorted = order.iter().map(|&i| texts[i].clone()).collect();
            (order, sorted)
        } else {
            ((0..texts.len()).collect(), texts.to_vec())
        };
        let batch_size = if self.is_gpu {
            self.batch_size
        } else {
            self.batch_size.min(32)
        };
        let preferred = self.pick_single_worker();
        let vectors = tokio::task::spawn_blocking(move || {
            let n_workers = workers.len();
            if n_workers > 1 && sorted.len() >= n_workers * 2 {
                // Interleave length-sorted items across workers so both P-core
                // shards get identical sequence-length distributions.
                let mut shard_indices: Vec<Vec<usize>> =
                    (0..n_workers).map(|_| Vec::new()).collect();
                let mut shard_texts: Vec<Vec<&str>> = (0..n_workers).map(|_| Vec::new()).collect();
                for (pos, (&orig_idx, text)) in order.iter().zip(sorted.iter()).enumerate() {
                    let lane = pos % n_workers;
                    shard_indices[lane].push(orig_idx);
                    shard_texts[lane].push(text.as_str());
                }
                let results: Vec<Result<Vec<Vec<f32>>, AppError>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = workers
                        .iter()
                        .zip(shard_texts.iter())
                        .map(|(worker, texts)| {
                            scope.spawn(move || {
                                let _pin = ThreadPinGuard::pin(worker.lead_cpu);
                                let mut engine = worker.engine.lock().map_err(|_| {
                                    runtime_error("embedding", "model mutex poisoned")
                                })?;
                                engine
                                    .embed(texts, Some(batch_size))
                                    .map_err(|e| runtime_error("embedding", e))
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .map_err(|_| runtime_error("embedding", "worker thread panicked"))?
                        })
                        .collect()
                });
                let mut restored = vec![Vec::new(); order.len()];
                for (indices, batch_res) in shard_indices.into_iter().zip(results) {
                    let raw = batch_res?;
                    if raw.len() != indices.len() {
                        return Err(runtime_error(
                            "embedding",
                            format!("expected {} embeddings, got {}", indices.len(), raw.len()),
                        ));
                    }
                    for (orig_idx, vec) in indices.into_iter().zip(raw) {
                        restored[orig_idx] = vec;
                    }
                }
                return Ok(restored);
            }

            let worker = &workers[preferred];
            let _pin = ThreadPinGuard::pin(worker.lead_cpu);
            let mut engine = worker
                .engine
                .lock()
                .map_err(|_| runtime_error("embedding", "model mutex poisoned"))?;
            let raw = engine
                .embed(&sorted, Some(batch_size))
                .map_err(|e| runtime_error("embedding", e))?;
            if raw.len() != order.len() {
                return Err(runtime_error(
                    "embedding",
                    format!("expected {} embeddings, got {}", order.len(), raw.len()),
                ));
            }
            let mut restored = vec![Vec::new(); order.len()];
            for (orig_idx, vec) in order.into_iter().zip(raw) {
                restored[orig_idx] = vec;
            }
            Ok(restored)
        })
        .await
        .map_err(|e| runtime_error("embedding", e))??;
        if let Some(bad) = vectors.iter().find(|vector| vector.len() != self.dim) {
            return Err(AppError::Config(format!(
                "local embedding model produced dimension {}, expected EMBEDDING_DIM={}",
                bad.len(),
                self.dim
            )));
        }
        if !vectors.iter().flatten().all(|value| value.is_finite()) {
            return Err(runtime_error(
                "embedding",
                "local embedding model produced a non-finite coordinate",
            ));
        }
        Ok(vectors)
    }
}

struct RerankWorker {
    engine: Mutex<TextRerank>,
    lead_cpu: Option<usize>,
}

pub struct LocalReranker {
    workers: Arc<Vec<RerankWorker>>,
    next_worker: AtomicUsize,
    default_score_threshold: f32,
    batch_size: usize,
}

impl LocalReranker {
    pub fn new(config: &LocalRerankerConfig, device: ResolvedDevice) -> Result<Self, AppError> {
        let model: RerankerModel = config.model.as_str().parse().map_err(|e: String| {
            AppError::Config(format!("RERANKER_MODEL is not a fastembed reranker: {e}"))
        })?;
        let eps = gpu_execution_providers(device);
        if !eps.is_empty() {
            let mut options = RerankInitOptions::new(model).with_execution_providers(eps);
            if let Some(dir) = &config.cache_dir {
                options = options.with_cache_dir(dir.clone());
            }
            let engine = TextRerank::try_new(options)
                .map_err(|e| AppError::Config(format!("cannot load local reranker model: {e}")))?;
            return Ok(Self {
                workers: Arc::new(vec![RerankWorker {
                    engine: Mutex::new(engine),
                    lead_cpu: None,
                }]),
                next_worker: AtomicUsize::new(0),
                default_score_threshold: config.default_score_threshold,
                batch_size: GPU_RERANK_BATCH,
            });
        }

        let cache_dir = resolve_cache_dir(config.cache_dir.as_ref());
        let quantized_files: Option<(PathBuf, TokenizerFiles)> = if let Some(qfile) =
            cpu_quantized_reranker_file(&model)
        {
            let info = TextRerank::get_model_info(&model);
            match hf_get_files(&info.model_code, &cache_dir, qfile) {
                Ok((path, tok)) => Some((path, tok)),
                Err(err) => {
                    tracing::warn!(error = %err, "quantized CPU reranker unavailable; falling back to FP32");
                    None
                }
            }
        } else {
            None
        };
        let plan = CpuPlan::detect();
        if quantized_files.is_some() {
            tracing::info!(
                model = %config.model,
                shards = plan.shards.len(),
                intra_threads = plan.shards.first().map(|s| s.intra_threads).unwrap_or(0),
                "loaded INT8 quantized CPU reranker model"
            );
        }

        let mut workers = Vec::with_capacity(plan.shards.len());
        for shard in &plan.shards {
            let engine = if let Some((ref path, ref tok)) = quantized_files {
                let ud =
                    UserDefinedRerankingModel::new(OnnxSource::File(path.clone()), tok.clone());
                let mut opts = RerankInitOptionsUserDefined::new()
                    .with_auto_device(device_policy(device))
                    .with_intra_threads(shard.intra_threads)
                    .with_session_config(
                        "session.intra_op.allow_spinning",
                        if shard.allow_spinning { "1" } else { "0" },
                    )
                    .with_session_config("session.inter_op.allow_spinning", "0")
                    .with_session_config("session.set_denormal_as_zero", "1");
                if let Some(ref aff) = shard.worker_affinities {
                    opts = opts.with_session_config("session.intra_op_thread_affinities", aff);
                }
                TextRerank::try_new_from_user_defined(ud, opts).map_err(|e| {
                    AppError::Config(format!("cannot load quantized local reranker model: {e}"))
                })?
            } else {
                let mut opts = RerankInitOptions::new(model.clone())
                    .with_auto_device(device_policy(device))
                    .with_intra_threads(shard.intra_threads)
                    .with_session_config(
                        "session.intra_op.allow_spinning",
                        if shard.allow_spinning { "1" } else { "0" },
                    )
                    .with_session_config("session.inter_op.allow_spinning", "0")
                    .with_session_config("session.set_denormal_as_zero", "1");
                if let Some(ref aff) = shard.worker_affinities {
                    opts = opts.with_session_config("session.intra_op_thread_affinities", aff);
                }
                if let Some(dir) = &config.cache_dir {
                    opts = opts.with_cache_dir(dir.clone());
                }
                TextRerank::try_new(opts).map_err(|e| {
                    AppError::Config(format!("cannot load local reranker model: {e}"))
                })?
            };
            workers.push(RerankWorker {
                engine: Mutex::new(engine),
                lead_cpu: shard.lead_cpu,
            });
        }
        Ok(Self {
            workers: Arc::new(workers),
            next_worker: AtomicUsize::new(0),
            default_score_threshold: config.default_score_threshold,
            batch_size: CPU_RERANK_BATCH,
        })
    }

    fn pick_single_worker(&self) -> usize {
        for (idx, worker) in self.workers.iter().enumerate() {
            if worker.engine.try_lock().is_ok() {
                return idx;
            }
        }
        self.next_worker.fetch_add(1, Ordering::Relaxed) % self.workers.len()
    }
}

#[async_trait]
impl Reranker for LocalReranker {
    fn kind(&self) -> &'static str {
        "local"
    }

    fn default_score_threshold(&self) -> f32 {
        self.default_score_threshold
    }

    async fn rerank(
        &self,
        query: &str,
        candidates: &[RerankCandidate<'_>],
        top_n: usize,
    ) -> Result<Vec<RerankHit>, AppError> {
        if candidates.is_empty() || top_n == 0 {
            return Ok(Vec::new());
        }
        let workers = Arc::clone(&self.workers);
        let query = query.to_owned();
        let batch_size = self.batch_size;
        let preferred = self.pick_single_worker();
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_unstable_by_key(|&i| candidates[i].text.len());
        let documents: Vec<String> = order
            .iter()
            .map(|&i| candidates[i].text.to_owned())
            .collect();
        let mut hits: Vec<RerankHit> = tokio::task::spawn_blocking(move || {
            let n_workers = workers.len();
            if n_workers > 1 && documents.len() >= n_workers * 2 {
                let mut shard_orig: Vec<Vec<usize>> = (0..n_workers).map(|_| Vec::new()).collect();
                let mut shard_docs: Vec<Vec<&str>> = (0..n_workers).map(|_| Vec::new()).collect();
                for (pos, (&orig_idx, doc)) in order.iter().zip(documents.iter()).enumerate() {
                    let lane = pos % n_workers;
                    shard_orig[lane].push(orig_idx);
                    shard_docs[lane].push(doc.as_str());
                }
                let q = query.as_str();
                let shard_results: Vec<Result<Vec<RerankHit>, AppError>> =
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = workers
                            .iter()
                            .zip(shard_orig.iter())
                            .zip(shard_docs.iter())
                            .map(|((worker, orig), docs)| {
                                scope.spawn(move || {
                                    let _pin = ThreadPinGuard::pin(worker.lead_cpu);
                                    let mut engine = worker.engine.lock().map_err(|_| {
                                        runtime_error("reranker", "model mutex poisoned")
                                    })?;
                                    let res = engine
                                        .rerank(q, docs.as_slice(), false, Some(batch_size))
                                        .map_err(|e| runtime_error("reranker", e))?;
                                    Ok(res
                                        .into_iter()
                                        .filter_map(|r| {
                                            orig.get(r.index).map(|&orig_index| RerankHit {
                                                index: orig_index,
                                                score: sigmoid(r.score),
                                            })
                                        })
                                        .collect())
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().map_err(|_| {
                                    runtime_error("reranker", "worker thread panicked")
                                })?
                            })
                            .collect()
                    });
                let mut merged = Vec::with_capacity(order.len());
                for part in shard_results {
                    merged.extend(part?);
                }
                return Ok(merged);
            }

            let worker = &workers[preferred];
            let _pin = ThreadPinGuard::pin(worker.lead_cpu);
            let mut engine = worker
                .engine
                .lock()
                .map_err(|_| runtime_error("reranker", "model mutex poisoned"))?;
            let results = engine
                .rerank(
                    query.as_str(),
                    documents.iter().map(String::as_str).collect::<Vec<_>>(),
                    false,
                    Some(batch_size),
                )
                .map_err(|e| runtime_error("reranker", e))?;
            Ok(results
                .into_iter()
                .filter_map(|result| {
                    order.get(result.index).map(|&orig_index| RerankHit {
                        index: orig_index,
                        score: sigmoid(result.score),
                    })
                })
                .collect())
        })
        .await
        .map_err(|e| runtime_error("reranker", e))??;
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_n);
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_plan_detects_valid_physical_p_cores() {
        let plan = CpuPlan::detect();
        assert!(!plan.shards.is_empty());
        let logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        for shard in &plan.shards {
            assert!(shard.intra_threads >= 1);
            assert!(shard.intra_threads <= logical);
            if let Some(lead) = shard.lead_cpu {
                assert!(lead < logical);
            }
        }
        #[cfg(target_os = "windows")]
        {
            let p_cores = detect_physical_p_cores();
            assert!(!p_cores.is_empty());
            assert!(p_cores.windows(2).all(|w| w[0] < w[1]));
            assert!(p_cores.iter().all(|&c| c < logical));
        }
    }
}
