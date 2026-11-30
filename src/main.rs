use std::process::ExitCode;
use std::sync::Arc;

use tracing_subscriber::EnvFilter;
use yuuzu_rag::AppError;
use yuuzu_rag::api;
use yuuzu_rag::config::AppConfig;
use yuuzu_rag::engine::RagEngine;

#[tokio::main]
async fn main() -> ExitCode {
    let dotenv = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
    if let Err(error) = dotenv
        && !error.not_found()
    {
        tracing::error!(%error, "cannot load .env");
        return ExitCode::FAILURE;
    }
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!(%error, "startup aborted");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), AppError> {
    let config = AppConfig::from_env()?;
    let bind_addr = config.bind_addr;
    let engine = Arc::new(RagEngine::new(config).await?);
    let health = engine.health().await;
    tracing::info!(
        resolved_device = %health.resolved_device,
        collection = %health.qdrant.collection,
        dim = health.qdrant.expected_dim,
        "engine ready"
    );
    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .map_err(|e| AppError::Config(format!("cannot bind {bind_addr}: {e}")))?;
    tracing::info!(%bind_addr, "listening");
    axum::serve(listener, api::router(engine))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| AppError::Internal(format!("server error: {e}")))
}

async fn shutdown_signal() {
    match tokio::signal::ctrl_c().await {
        Ok(()) => tracing::info!("shutdown signal received"),
        Err(error) => {
            tracing::error!(%error, "cannot listen for ctrl-c; graceful shutdown is unavailable");
            std::future::pending::<()>().await;
        }
    }
}
