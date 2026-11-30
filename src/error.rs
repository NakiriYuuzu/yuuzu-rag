use reqwest::StatusCode;
use serde::{Deserialize, Serialize};

const MAX_UPSTREAM_BODY_CHARS: usize = 512;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("invalid configuration: {0}")]
    Config(String),
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("payload too large: {0}")]
    PayloadTooLarge(String),
    #[error("too many requests, retry after {retry_after_secs}s")]
    TooManyRequests { retry_after_secs: u64 },
    #[error("{provider} transport failure: {message}")]
    UpstreamTransport {
        provider: &'static str,
        message: String,
        timed_out: bool,
    },
    #[error("{provider} responded with HTTP {status}: {body}")]
    UpstreamStatus {
        provider: &'static str,
        status: u16,
        body: String,
    },
    #[error("{provider} returned an invalid response: {message}")]
    UpstreamInvalidResponse {
        provider: &'static str,
        message: String,
    },
    #[error("{provider} circuit breaker is open")]
    CircuitOpen { provider: &'static str },
    #[error("service unavailable: {0}")]
    Unavailable(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl AppError {
    pub fn upstream_status(provider: &'static str, status: u16, body: &str) -> Self {
        Self::UpstreamStatus {
            provider,
            status,
            body: body.chars().take(MAX_UPSTREAM_BODY_CHARS).collect(),
        }
    }

    pub fn invalid_response(provider: &'static str, message: impl Into<String>) -> Self {
        Self::UpstreamInvalidResponse {
            provider,
            message: message.into(),
        }
    }

    /// Retry eligibility: only failures a repeat attempt can plausibly cure.
    pub fn is_transient(&self) -> bool {
        match self {
            Self::UpstreamTransport { .. } => true,
            Self::UpstreamStatus { status, .. } => matches!(status, 429 | 502 | 503 | 504),
            _ => false,
        }
    }

    /// Circuit-breaker classification: the upstream itself is unhealthy. Client
    /// errors (4xx other than 429) say nothing about upstream health.
    pub fn is_circuit_failure(&self) -> bool {
        match self {
            Self::UpstreamTransport { .. } | Self::UpstreamInvalidResponse { .. } => true,
            Self::UpstreamStatus { status, .. } => *status == 429 || *status >= 500,
            _ => false,
        }
    }

    pub fn status(&self) -> StatusCode {
        match self {
            Self::Config(_) | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::TooManyRequests { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::UpstreamTransport {
                timed_out: true, ..
            } => StatusCode::GATEWAY_TIMEOUT,
            Self::UpstreamTransport { .. }
            | Self::UpstreamStatus { .. }
            | Self::UpstreamInvalidResponse { .. } => StatusCode::BAD_GATEWAY,
            Self::CircuitOpen { .. } | Self::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "CONFIG_ERROR",
            Self::BadRequest(_) => "BAD_REQUEST",
            Self::NotFound(_) => "NOT_FOUND",
            Self::PayloadTooLarge(_) => "PAYLOAD_TOO_LARGE",
            Self::TooManyRequests { .. } => "TOO_MANY_REQUESTS",
            Self::UpstreamTransport {
                timed_out: true, ..
            } => "UPSTREAM_TIMEOUT",
            Self::UpstreamTransport { .. } => "UPSTREAM_UNREACHABLE",
            Self::UpstreamStatus { .. } => "UPSTREAM_ERROR",
            Self::UpstreamInvalidResponse { .. } => "UPSTREAM_INVALID_RESPONSE",
            Self::CircuitOpen { .. } => "CIRCUIT_OPEN",
            Self::Unavailable(_) => "SERVICE_UNAVAILABLE",
            Self::Internal(_) => "INTERNAL_ERROR",
        }
    }

    pub fn retry_after_secs(&self) -> Option<u64> {
        match self {
            Self::TooManyRequests { retry_after_secs } => Some(*retry_after_secs),
            _ => None,
        }
    }

    pub fn to_body(&self) -> ErrorBody {
        ErrorBody {
            error: ErrorDetail {
                code: self.code().to_owned(),
                message: self.to_string(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorDetail {
    pub code: String,
    pub message: String,
}
