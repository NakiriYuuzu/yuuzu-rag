pub mod openai;
pub mod reranker;

#[cfg(feature = "local-models")]
pub mod local;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::HeaderMap;
use serde::Serialize;
use serde::de::DeserializeOwned;
use url::Url;

use crate::config::{
    AppConfig, EmbeddingConfig, LlmConfig, RerankerConfig, ResilienceConfig, ResolvedDevice,
};
use crate::error::AppError;
use crate::resilience::{BreakerState, CircuitBreaker, QueryEmbedCache, RetryPolicy};

pub use openai::{OpenAiChatLlm, OpenAiDenseEmbedder};
pub use reranker::{CustomApiReranker, NoopReranker};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

#[async_trait]
pub trait ChatLlm: Send + Sync {
    fn kind(&self) -> &'static str;

    async fn complete(&self, messages: &[ChatMessage]) -> Result<String, AppError>;

    fn circuit_state(&self) -> Option<BreakerState> {
        None
    }
}

#[async_trait]
pub trait DenseEmbedder: Send + Sync {
    fn kind(&self) -> &'static str;

    fn dim(&self) -> usize;

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, AppError>;

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, AppError> {
        let mut vectors = self.embed_documents(&[query.to_owned()]).await?;
        vectors
            .pop()
            .ok_or_else(|| AppError::Internal(format!("{} returned no query vector", self.kind())))
    }

    fn circuit_state(&self) -> Option<BreakerState> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankCandidate<'a> {
    pub text: &'a str,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankHit {
    pub index: usize,
    pub score: f32,
}

#[async_trait]
pub trait Reranker: Send + Sync {
    fn kind(&self) -> &'static str;

    fn default_score_threshold(&self) -> f32;

    async fn rerank(
        &self,
        query: &str,
        candidates: &[RerankCandidate<'_>],
        top_n: usize,
    ) -> Result<Vec<RerankHit>, AppError>;

    fn circuit_state(&self) -> Option<BreakerState> {
        None
    }
}

pub struct CachedDenseEmbedder {
    inner: Arc<dyn DenseEmbedder>,
    cache: QueryEmbedCache,
}

impl CachedDenseEmbedder {
    pub fn new(inner: Arc<dyn DenseEmbedder>, cache: QueryEmbedCache) -> Self {
        Self { inner, cache }
    }
}

#[async_trait]
impl DenseEmbedder for CachedDenseEmbedder {
    fn kind(&self) -> &'static str {
        self.inner.kind()
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, AppError> {
        self.inner.embed_documents(texts).await
    }

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, AppError> {
        if let Some(vector) = self.cache.get(query) {
            return Ok(vector);
        }
        let vector = self.inner.embed_query(query).await?;
        self.cache.insert(query.to_owned(), vector.clone());
        Ok(vector)
    }

    fn circuit_state(&self) -> Option<BreakerState> {
        self.inner.circuit_state()
    }
}

pub struct Providers {
    pub llm: Arc<dyn ChatLlm>,
    pub embedder: Arc<dyn DenseEmbedder>,
    pub reranker: Arc<dyn Reranker>,
}

pub struct ProviderFactory;

impl ProviderFactory {
    pub fn build(config: &AppConfig, device: ResolvedDevice) -> Result<Providers, AppError> {
        Ok(Providers {
            llm: Self::llm(config)?,
            embedder: Self::embedder(config, device)?,
            reranker: Self::reranker(config, device)?,
        })
    }

    pub fn llm(config: &AppConfig) -> Result<Arc<dyn ChatLlm>, AppError> {
        match &config.llm {
            LlmConfig::OpenAiCompatible(llm) => {
                Ok(Arc::new(OpenAiChatLlm::new(llm, &config.resilience)?))
            }
        }
    }

    pub fn embedder(
        config: &AppConfig,
        device: ResolvedDevice,
    ) -> Result<Arc<dyn DenseEmbedder>, AppError> {
        let base: Arc<dyn DenseEmbedder> = match &config.embedding {
            EmbeddingConfig::OpenAiCompatible(embedding) => {
                Arc::new(OpenAiDenseEmbedder::new(embedding, &config.resilience)?)
            }
            EmbeddingConfig::Local(embedding) => local_embedder(embedding, device)?,
        };
        let limits = &config.limits;
        if limits.query_embed_cache_capacity == 0 {
            return Ok(base);
        }
        Ok(Arc::new(CachedDenseEmbedder::new(
            base,
            QueryEmbedCache::new(
                limits.query_embed_cache_capacity,
                limits.query_embed_cache_ttl,
            ),
        )))
    }

    pub fn reranker(
        config: &AppConfig,
        device: ResolvedDevice,
    ) -> Result<Arc<dyn Reranker>, AppError> {
        match &config.reranker {
            RerankerConfig::CustomApi(reranker) => Ok(Arc::new(CustomApiReranker::new(
                reranker,
                &config.resilience,
            )?)),
            RerankerConfig::Local(reranker) => local_reranker(reranker, device),
            RerankerConfig::None {
                default_score_threshold,
            } => Ok(Arc::new(NoopReranker::new(*default_score_threshold))),
        }
    }
}

#[cfg(feature = "local-models")]
fn local_embedder(
    config: &crate::config::LocalEmbeddingConfig,
    device: ResolvedDevice,
) -> Result<Arc<dyn DenseEmbedder>, AppError> {
    Ok(Arc::new(local::LocalDenseEmbedder::new(config, device)?))
}

#[cfg(not(feature = "local-models"))]
fn local_embedder(
    _config: &crate::config::LocalEmbeddingConfig,
    _device: ResolvedDevice,
) -> Result<Arc<dyn DenseEmbedder>, AppError> {
    Err(AppError::Config(
        "EMBEDDING_PROVIDER=local requires the `local-models` Cargo feature".to_owned(),
    ))
}

#[cfg(feature = "local-models")]
fn local_reranker(
    config: &crate::config::LocalRerankerConfig,
    device: ResolvedDevice,
) -> Result<Arc<dyn Reranker>, AppError> {
    Ok(Arc::new(local::LocalReranker::new(config, device)?))
}

#[cfg(not(feature = "local-models"))]
fn local_reranker(
    _config: &crate::config::LocalRerankerConfig,
    _device: ResolvedDevice,
) -> Result<Arc<dyn Reranker>, AppError> {
    Err(AppError::Config(
        "RERANKER_PROVIDER=local requires the `local-models` Cargo feature".to_owned(),
    ))
}

pub(crate) struct HttpTransport {
    provider: &'static str,
    client: reqwest::Client,
    retry: RetryPolicy,
    breaker: CircuitBreaker,
}

impl HttpTransport {
    pub(crate) fn new(
        provider: &'static str,
        connect_timeout: Duration,
        timeout: Duration,
        resilience: &ResilienceConfig,
    ) -> Result<Self, AppError> {
        let client = reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .timeout(timeout)
            .build()
            .map_err(|e| AppError::Config(format!("cannot build {provider} HTTP client: {e}")))?;
        Ok(Self {
            provider,
            client,
            retry: RetryPolicy::new(
                resilience.http_max_retries,
                resilience.http_retry_base_delay,
                resilience.http_retry_max_delay,
            ),
            breaker: CircuitBreaker::new(
                provider,
                resilience.circuit_breaker_failure_threshold,
                resilience.circuit_breaker_cooldown,
            ),
        })
    }

    pub(crate) fn breaker_state(&self) -> BreakerState {
        self.breaker.state()
    }

    pub(crate) async fn post_json<B, R>(
        &self,
        url: &Url,
        headers: &HeaderMap,
        body: &B,
    ) -> Result<R, AppError>
    where
        B: Serialize + Sync,
        R: DeserializeOwned,
    {
        self.breaker
            .call(self.retry.run(|| self.send_once(url, headers, body)))
            .await
    }

    /// Posts a multipart form; `form` is rebuilt for every retry attempt because
    /// a multipart body cannot be replayed.
    pub(crate) async fn post_multipart<R, F>(
        &self,
        url: &Url,
        headers: &HeaderMap,
        form: F,
    ) -> Result<R, AppError>
    where
        R: DeserializeOwned,
        F: Fn() -> Result<reqwest::multipart::Form, AppError> + Sync,
    {
        self.breaker
            .call(self.retry.run(|| async {
                let request = self
                    .client
                    .post(url.clone())
                    .headers(headers.clone())
                    .multipart(form()?);
                self.execute(request).await
            }))
            .await
    }

    async fn send_once<B, R>(&self, url: &Url, headers: &HeaderMap, body: &B) -> Result<R, AppError>
    where
        B: Serialize + Sync,
        R: DeserializeOwned,
    {
        let request = self
            .client
            .post(url.clone())
            .headers(headers.clone())
            .json(body);
        self.execute(request).await
    }

    async fn execute<R>(&self, request: reqwest::RequestBuilder) -> Result<R, AppError>
    where
        R: DeserializeOwned,
    {
        let response = request.send().await.map_err(|e| self.transport_error(e))?;
        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .map_err(|e| self.transport_error(e))?;
        if !status.is_success() {
            return Err(AppError::upstream_status(
                self.provider,
                status.as_u16(),
                &String::from_utf8_lossy(&bytes),
            ));
        }
        serde_json::from_slice(&bytes).map_err(|e| {
            AppError::invalid_response(self.provider, format!("cannot decode JSON body: {e}"))
        })
    }

    fn transport_error(&self, error: reqwest::Error) -> AppError {
        AppError::UpstreamTransport {
            provider: self.provider,
            timed_out: error.is_timeout(),
            message: error.to_string(),
        }
    }
}

pub(crate) fn endpoint(base: &Url, suffix: &str) -> Url {
    let mut url = base.clone();
    let trimmed = url.path().trim_end_matches('/');
    let path = if trimmed.ends_with(suffix) {
        trimmed.to_owned()
    } else {
        format!("{trimmed}{suffix}")
    };
    url.set_path(&path);
    url
}

pub(crate) fn bearer_headers(
    api_key: Option<&secrecy::SecretString>,
) -> Result<HeaderMap, AppError> {
    use secrecy::ExposeSecret;
    let mut headers = HeaderMap::new();
    if let Some(key) = api_key {
        let secret = key.expose_secret().trim();
        if !secret.is_empty() {
            let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {secret}"))
                .map_err(|_| {
                    AppError::Config(
                        "API key contains characters not allowed in an HTTP header".to_owned(),
                    )
                })?;
            value.set_sensitive(true);
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    Ok(headers)
}

pub(crate) fn merge_provider_headers(
    api_key: Option<&secrecy::SecretString>,
    extra_headers: &HeaderMap,
) -> Result<HeaderMap, AppError> {
    let mut headers = bearer_headers(api_key)?;
    headers.extend(extra_headers.clone());
    Ok(headers)
}

#[cfg(test)]
mod tests {
    use super::endpoint;
    use url::Url;

    fn joined(base: &str, suffix: &str) -> String {
        endpoint(&Url::parse(base).unwrap(), suffix).to_string()
    }

    #[test]
    fn endpoint_appends_suffix_to_plain_and_slashed_bases() {
        assert_eq!(
            joined("https://host/v1", "/embeddings"),
            "https://host/v1/embeddings"
        );
        assert_eq!(
            joined("https://host/v1/", "/embeddings"),
            "https://host/v1/embeddings"
        );
        assert_eq!(
            joined("http://docling:5001", "/v1/convert/file"),
            "http://docling:5001/v1/convert/file"
        );
    }

    #[test]
    fn endpoint_keeps_full_paths_without_trailing_slash() {
        assert_eq!(
            joined("https://host/v1/embeddings", "/embeddings"),
            "https://host/v1/embeddings"
        );
        assert_eq!(
            joined("https://host/v1/embeddings/", "/embeddings"),
            "https://host/v1/embeddings"
        );
    }

    #[test]
    fn endpoint_preserves_query_string_and_port() {
        assert_eq!(
            joined("https://host:8443/v1?api-version=2024", "/embeddings"),
            "https://host:8443/v1/embeddings?api-version=2024"
        );
        assert_eq!(
            joined(
                "https://host/v1/embeddings/?api-version=2024",
                "/embeddings"
            ),
            "https://host/v1/embeddings?api-version=2024"
        );
    }
}
