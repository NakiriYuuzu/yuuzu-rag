use async_trait::async_trait;
use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::config::{OpenAiEmbeddingConfig, OpenAiLlmConfig, ResilienceConfig};
use crate::error::AppError;
use crate::resilience::BreakerState;

use super::{
    ChatLlm, ChatMessage, DenseEmbedder, HttpTransport, endpoint, merge_provider_headers,
};

const LLM_PROVIDER: &str = "llm";
const EMBEDDING_PROVIDER: &str = "embedding";

pub struct OpenAiChatLlm {
    kind: &'static str,
    http: HttpTransport,
    url: Url,
    headers: HeaderMap,
    model: String,
    temperature: f32,
}

impl OpenAiChatLlm {
    pub fn new(config: &OpenAiLlmConfig, resilience: &ResilienceConfig) -> Result<Self, AppError> {
        let headers = merge_provider_headers(config.api_key.as_ref(), &config.extra_headers)?;
        Ok(Self {
            kind: if config.custom_provider {
                "custom_provider"
            } else {
                "openai_compatible"
            },
            http: HttpTransport::new(
                LLM_PROVIDER,
                config.connect_timeout,
                config.timeout,
                resilience,
            )?,
            url: endpoint(&config.base_url, "/chat/completions"),
            headers,
            model: config.model.as_str().to_owned(),
            temperature: config.temperature,
        })
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    temperature: f32,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[async_trait]
impl ChatLlm for OpenAiChatLlm {
    fn kind(&self) -> &'static str {
        self.kind
    }

    async fn complete(&self, messages: &[ChatMessage]) -> Result<String, AppError> {
        let request = ChatRequest {
            model: &self.model,
            messages,
            temperature: self.temperature,
        };
        let response: ChatResponse = self
            .http
            .post_json(&self.url, &self.headers, &request)
            .await?;
        response
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message.content)
            .ok_or_else(|| {
                AppError::invalid_response(
                    LLM_PROVIDER,
                    "response has no choices[0].message.content",
                )
            })
    }

    fn circuit_state(&self) -> Option<BreakerState> {
        Some(self.http.breaker_state())
    }
}

pub struct OpenAiDenseEmbedder {
    kind: &'static str,
    http: HttpTransport,
    url: Url,
    headers: HeaderMap,
    model: String,
    dim: usize,
    batch_size: usize,
    send_dimensions: bool,
}

impl OpenAiDenseEmbedder {
    pub fn new(
        config: &OpenAiEmbeddingConfig,
        resilience: &ResilienceConfig,
    ) -> Result<Self, AppError> {
        Ok(Self {
            kind: if config.custom_provider {
                "custom_provider"
            } else {
                "openai_compatible"
            },
            http: HttpTransport::new(
                EMBEDDING_PROVIDER,
                config.connect_timeout,
                config.timeout,
                resilience,
            )?,
            url: endpoint(&config.base_url, "/embeddings"),
            headers: merge_provider_headers(config.api_key.as_ref(), &config.extra_headers)?,
            model: config.model.as_str().to_owned(),
            dim: config.dim.get(),
            batch_size: config.batch_size.get(),
            send_dimensions: config.send_dimensions,
        })
    }

    async fn embed_batch(&self, batch: &[String]) -> Result<Vec<Vec<f32>>, AppError> {
        let request = EmbeddingRequest {
            model: &self.model,
            input: batch,
            dimensions: self.send_dimensions.then_some(self.dim),
        };
        let response: EmbeddingResponse = self
            .http
            .post_json(&self.url, &self.headers, &request)
            .await?;
        order_and_validate(response.data, batch.len(), self.dim)
    }
}

#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<usize>,
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingDatum>,
}

#[derive(Deserialize)]
struct EmbeddingDatum {
    embedding: Vec<f32>,
    #[serde(default)]
    index: Option<usize>,
}

fn order_and_validate(
    data: Vec<EmbeddingDatum>,
    expected_count: usize,
    dim: usize,
) -> Result<Vec<Vec<f32>>, AppError> {
    if data.len() != expected_count {
        return Err(AppError::invalid_response(
            EMBEDDING_PROVIDER,
            format!("expected {expected_count} embeddings, got {}", data.len()),
        ));
    }
    let mut slots: Vec<Option<Vec<f32>>> = vec![None; expected_count];
    for (position, datum) in data.into_iter().enumerate() {
        let index = datum.index.unwrap_or(position);
        if datum.embedding.len() != dim {
            return Err(AppError::invalid_response(
                EMBEDDING_PROVIDER,
                format!(
                    "embedding {index} has dimension {}, expected EMBEDDING_DIM={dim}",
                    datum.embedding.len()
                ),
            ));
        }
        if !datum.embedding.iter().all(|value| value.is_finite()) {
            return Err(AppError::invalid_response(
                EMBEDDING_PROVIDER,
                format!("embedding {index} contains a non-finite coordinate"),
            ));
        }
        let slot = slots.get_mut(index).ok_or_else(|| {
            AppError::invalid_response(
                EMBEDDING_PROVIDER,
                format!("embedding index {index} is out of range"),
            )
        })?;
        if slot.replace(datum.embedding).is_some() {
            return Err(AppError::invalid_response(
                EMBEDDING_PROVIDER,
                format!("embedding index {index} appears more than once"),
            ));
        }
    }
    slots
        .into_iter()
        .map(|slot| {
            slot.ok_or_else(|| {
                AppError::invalid_response(EMBEDDING_PROVIDER, "embedding indices are incomplete")
            })
        })
        .collect()
}

#[async_trait]
impl DenseEmbedder for OpenAiDenseEmbedder {
    fn kind(&self) -> &'static str {
        self.kind
    }

    fn dim(&self) -> usize {
        self.dim
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, AppError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batches: Vec<&[String]> = texts.chunks(self.batch_size).collect();
        if batches.len() == 1 {
            return self.embed_batch(batches[0]).await;
        }
        let mut vectors = Vec::with_capacity(texts.len());
        for wave in batches.chunks(4) {
            match wave {
                [b0] => vectors.extend(self.embed_batch(b0).await?),
                [b0, b1] => {
                    let (v0, v1) = tokio::try_join!(self.embed_batch(b0), self.embed_batch(b1))?;
                    vectors.extend(v0);
                    vectors.extend(v1);
                }
                [b0, b1, b2] => {
                    let (v0, v1, v2) = tokio::try_join!(
                        self.embed_batch(b0),
                        self.embed_batch(b1),
                        self.embed_batch(b2)
                    )?;
                    vectors.extend(v0);
                    vectors.extend(v1);
                    vectors.extend(v2);
                }
                [b0, b1, b2, b3] => {
                    let (v0, v1, v2, v3) = tokio::try_join!(
                        self.embed_batch(b0),
                        self.embed_batch(b1),
                        self.embed_batch(b2),
                        self.embed_batch(b3)
                    )?;
                    vectors.extend(v0);
                    vectors.extend(v1);
                    vectors.extend(v2);
                    vectors.extend(v3);
                }
                _ => unreachable!("wave length is capped at 4"),
            }
        }
        Ok(vectors)
    }

    fn circuit_state(&self) -> Option<BreakerState> {
        Some(self.http.breaker_state())
    }
}
