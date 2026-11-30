use std::collections::HashSet;

use async_trait::async_trait;
use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::config::{CustomApiRerankerConfig, ResilienceConfig};
use crate::error::AppError;
use crate::resilience::BreakerState;

use super::{
    HttpTransport, RerankCandidate, RerankHit, Reranker, endpoint, merge_provider_headers,
};

const RERANKER_PROVIDER: &str = "reranker";

pub struct CustomApiReranker {
    kind: &'static str,
    http: HttpTransport,
    url: Url,
    headers: HeaderMap,
    model: String,
    default_score_threshold: f32,
}

impl CustomApiReranker {
    pub fn new(
        config: &CustomApiRerankerConfig,
        resilience: &ResilienceConfig,
    ) -> Result<Self, AppError> {
        Ok(Self {
            kind: if config.custom_provider {
                "custom_provider"
            } else {
                "custom_api"
            },
            http: HttpTransport::new(
                RERANKER_PROVIDER,
                config.connect_timeout,
                config.timeout,
                resilience,
            )?,
            url: endpoint(&config.base_url, "/rerank"),
            headers: merge_provider_headers(config.api_key.as_ref(), &config.extra_headers)?,
            model: config.model.as_str().to_owned(),
            default_score_threshold: config.default_score_threshold,
        })
    }
}

#[derive(Serialize)]
struct RerankRequest<'a> {
    model: &'a str,
    query: &'a str,
    documents: Vec<&'a str>,
    top_n: usize,
}

#[derive(Deserialize)]
struct RerankResponse {
    results: Vec<RerankResult>,
}

#[derive(Deserialize)]
struct RerankResult {
    index: usize,
    #[serde(default)]
    relevance_score: Option<f32>,
    #[serde(default)]
    score: Option<f32>,
}

#[async_trait]
impl Reranker for CustomApiReranker {
    fn kind(&self) -> &'static str {
        self.kind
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
        let top_n = top_n.min(candidates.len());
        if top_n == 0 {
            return Ok(Vec::new());
        }
        let request = RerankRequest {
            model: &self.model,
            query,
            documents: candidates.iter().map(|candidate| candidate.text).collect(),
            top_n,
        };
        let response: RerankResponse = self
            .http
            .post_json(&self.url, &self.headers, &request)
            .await?;
        let mut seen = HashSet::with_capacity(response.results.len());
        let mut hits = response
            .results
            .into_iter()
            .map(|result| {
                if result.index >= candidates.len() {
                    return Err(AppError::invalid_response(
                        RERANKER_PROVIDER,
                        format!(
                            "result index {} is out of bounds for {} documents",
                            result.index,
                            candidates.len()
                        ),
                    ));
                }
                if !seen.insert(result.index) {
                    return Err(AppError::invalid_response(
                        RERANKER_PROVIDER,
                        format!("result index {} appears more than once", result.index),
                    ));
                }
                let score = result.relevance_score.or(result.score).ok_or_else(|| {
                    AppError::invalid_response(
                        RERANKER_PROVIDER,
                        format!(
                            "result {} has neither relevance_score nor score",
                            result.index
                        ),
                    )
                })?;
                if !score.is_finite() {
                    return Err(AppError::invalid_response(
                        RERANKER_PROVIDER,
                        format!("result {} has a non-finite score", result.index),
                    ));
                }
                Ok(RerankHit {
                    index: result.index,
                    score,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_n);
        Ok(hits)
    }

    fn circuit_state(&self) -> Option<BreakerState> {
        Some(self.http.breaker_state())
    }
}

pub struct NoopReranker {
    default_score_threshold: f32,
}

impl NoopReranker {
    pub fn new(default_score_threshold: f32) -> Self {
        Self {
            default_score_threshold,
        }
    }
}

#[async_trait]
impl Reranker for NoopReranker {
    fn kind(&self) -> &'static str {
        "none"
    }

    fn default_score_threshold(&self) -> f32 {
        self.default_score_threshold
    }

    async fn rerank(
        &self,
        _query: &str,
        candidates: &[RerankCandidate<'_>],
        top_n: usize,
    ) -> Result<Vec<RerankHit>, AppError> {
        Ok(candidates
            .iter()
            .enumerate()
            .take(top_n)
            .map(|(index, candidate)| RerankHit {
                index,
                score: candidate.score,
            })
            .collect())
    }
}
