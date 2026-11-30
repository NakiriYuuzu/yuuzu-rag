use std::any::Any;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::multipart::MultipartError;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use serde::Deserialize;
use tower_http::catch_panic::CatchPanicLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::domain::{
    AclGroups, ChatRequest, ChatResponse, DeleteDocumentResponse, HealthResponse, HealthStatus,
    ListChunksQuery, ListChunksResponse, ListDocumentsResponse, ListKbsResponse, PatchChunkRequest,
    PatchChunkResponse, RetrievalRequest, RetrievalResponse, SettingsResponse,
    UpdateSettingsRequest, UpdateSettingsResponse, UploadDocumentResponse,
};
use crate::engine::{IngestRequest, RagEngine};
use crate::error::AppError;
use crate::resilience::RateLimiter;

const MULTIPART_OVERHEAD_BYTES: usize = 64 * 1024;

const UI_INDEX_HTML: &str = include_str!("ui/index.html");
const UI_STYLES_CSS: &str = include_str!("ui/styles.css");
const UI_APP_JS: &str = include_str!("ui/app.js");
include!(concat!(env!("OUT_DIR"), "/ui_vendor.rs"));

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let status = self.status();
        if status.is_server_error() {
            tracing::error!(code = self.code(), error = %self, "request failed");
        } else {
            tracing::debug!(code = self.code(), error = %self, "request rejected");
        }
        let mut response = (status, Json(self.to_body())).into_response();
        if let Some(secs) = self.retry_after_secs() {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(secs));
        }
        response
    }
}

#[derive(Clone)]
struct AppState {
    engine: Arc<RagEngine>,
    limiter: Arc<RateLimiter>,
}

pub fn router(engine: Arc<RagEngine>) -> Router {
    let limits = &engine.config().limits;
    let max_upload = limits.max_upload_bytes.get();
    let state = AppState {
        limiter: Arc::new(RateLimiter::new(
            limits.rate_limit_rps,
            limits.rate_limit_burst,
        )),
        engine,
    };
    let limited = Router::new()
        .route(
            "/api/v1/kbs/{kb_id}/documents",
            post(upload_document)
                .layer(DefaultBodyLimit::max(max_upload + MULTIPART_OVERHEAD_BYTES))
                .get(list_documents),
        )
        .route("/api/v1/kbs", get(list_kbs))
        .route("/api/v1/retrieval/test", post(retrieval_test))
        .route("/api/v1/chat", post(chat))
        .route("/api/v1/kbs/{kb_id}/chunks", get(list_chunks))
        .route("/api/v1/chunks/{chunk_id}", patch(patch_chunk))
        .route("/api/v1/documents/{doc_id}", delete(delete_document))
        .route("/api/v1/documents/{doc_id}/file", get(get_document_file))
        .route("/api/v1/settings", get(get_settings).put(update_settings))
        .route_layer(middleware::from_fn_with_state(state.clone(), rate_limit));
    Router::new()
        .route("/", get(ui_index))
        .route("/ui/styles.css", get(ui_styles))
        .route("/ui/app.js", get(ui_script))
        .route("/ui/vendor/{*path}", get(ui_vendor))
        .route("/api/v1/health", get(health))
        .merge(limited)
        .fallback(not_found)
        .with_state(state)
        .layer(TraceLayer::new_for_http())
        .layer(CatchPanicLayer::custom(panic_response))
}

fn panic_response(panic: Box<dyn Any + Send + 'static>) -> Response<Body> {
    let detail = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("unknown panic");
    AppError::Internal(format!("handler panicked: {detail}")).into_response()
}

async fn not_found() -> AppError {
    AppError::NotFound("no such endpoint".to_owned())
}

async fn rate_limit(State(state): State<AppState>, request: Request, next: Next) -> Response {
    match state.limiter.try_acquire() {
        Ok(()) => next.run(request).await,
        Err(error) => error.into_response(),
    }
}

fn json_body<T>(payload: Result<Json<T>, JsonRejection>) -> Result<T, AppError> {
    payload
        .map(|Json(value)| value)
        .map_err(|rejection| AppError::BadRequest(rejection.body_text()))
}

fn path_param<T>(param: Result<Path<T>, PathRejection>) -> Result<T, AppError> {
    param
        .map(|Path(value)| value)
        .map_err(|rejection| AppError::BadRequest(rejection.body_text()))
}

fn embedded_asset(content_type: &'static str, body: &'static str) -> Response {
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

async fn ui_index() -> Response {
    embedded_asset("text/html; charset=utf-8", UI_INDEX_HTML)
}

async fn ui_styles() -> Response {
    embedded_asset("text/css; charset=utf-8", UI_STYLES_CSS)
}

async fn ui_script() -> Response {
    embedded_asset("application/javascript; charset=utf-8", UI_APP_JS)
}

/// Vendored PDF.js files the workbench loads to draw citation chunk images.
async fn ui_vendor(path: Result<Path<String>, PathRejection>) -> Result<Response, AppError> {
    let path = path_param(path)?;
    let index = UI_VENDOR
        .binary_search_by(|(name, _)| (*name).cmp(path.as_str()))
        .map_err(|_| AppError::NotFound(format!("no such UI asset: {path}")))?;
    let content_type = match path.rsplit_once('.').map(|(_, ext)| ext) {
        Some("mjs" | "js") => "text/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    };
    Ok((
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        UI_VENDOR[index].1,
    )
        .into_response())
}

async fn health(State(state): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    let health = state.engine.health().await;
    let status = match health.status {
        HealthStatus::Error => StatusCode::SERVICE_UNAVAILABLE,
        HealthStatus::Ok | HealthStatus::Degraded => StatusCode::OK,
    };
    (status, Json(health))
}

fn multipart_error(error: MultipartError) -> AppError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        AppError::PayloadTooLarge(error.body_text())
    } else {
        AppError::BadRequest(format!("invalid multipart body: {}", error.body_text()))
    }
}

fn parse_bool_field(raw: &str) -> Result<bool, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(AppError::BadRequest(format!(
            "replace_existing={other:?} is invalid: expected true or false"
        ))),
    }
}

async fn upload_document(
    State(state): State<AppState>,
    kb_id: Result<Path<String>, PathRejection>,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Result<Json<UploadDocumentResponse>, AppError> {
    // Reject before `next_field` pulls any of the (up to MAX_UPLOAD_BYTES) body.
    let permit = state.engine.try_acquire_ingest_permit()?;
    let kb_id = path_param(kb_id)?;
    let mut multipart = multipart.map_err(|rejection| {
        AppError::BadRequest(format!(
            "expected multipart/form-data: {}",
            rejection.body_text()
        ))
    })?;
    let max_upload = state.engine.config().limits.max_upload_bytes.get();
    let mut file: Option<(String, Vec<u8>)> = None;
    let mut acl_groups: Option<AclGroups> = None;
    let mut template_type = None;
    let mut effective_date = None;
    let mut replace_existing = true;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "file" => {
                let filename = field
                    .file_name()
                    .map(str::to_owned)
                    .filter(|name| !name.trim().is_empty())
                    .ok_or_else(|| {
                        AppError::BadRequest("the file field must carry a filename".to_owned())
                    })?;
                let bytes = field.bytes().await.map_err(multipart_error)?;
                if bytes.len() > max_upload {
                    return Err(AppError::PayloadTooLarge(format!(
                        "file is {} bytes, MAX_UPLOAD_BYTES={max_upload}",
                        bytes.len()
                    )));
                }
                file = Some((filename, bytes.to_vec()));
            }
            "acl_groups" => {
                let raw = field.text().await.map_err(multipart_error)?;
                acl_groups = Some(AclGroups::parse_field(&raw)?);
            }
            "template_type" => template_type = Some(field.text().await.map_err(multipart_error)?),
            "effective_date" => {
                effective_date = Some(field.text().await.map_err(multipart_error)?);
            }
            "replace_existing" => {
                replace_existing = parse_bool_field(&field.text().await.map_err(multipart_error)?)?;
            }
            _ => {}
        }
    }
    let (filename, bytes) =
        file.ok_or_else(|| AppError::BadRequest("multipart field `file` is required".to_owned()))?;
    let acl_groups = acl_groups.ok_or_else(|| {
        AppError::BadRequest("multipart field `acl_groups` is required".to_owned())
    })?;
    let response = state
        .engine
        .ingest_document_with_permit(
            IngestRequest {
                kb_id,
                filename,
                bytes,
                acl_groups,
                template_type,
                effective_date,
                replace_existing,
            },
            permit,
        )
        .await?;
    Ok(Json(response))
}

async fn retrieval_test(
    State(state): State<AppState>,
    payload: Result<Json<RetrievalRequest>, JsonRejection>,
) -> Result<Json<RetrievalResponse>, AppError> {
    let request = json_body(payload)?;
    Ok(Json(state.engine.retrieve(&request).await?))
}

async fn chat(
    State(state): State<AppState>,
    payload: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Json<ChatResponse>, AppError> {
    let request = json_body(payload)?;
    Ok(Json(state.engine.chat(&request).await?))
}

async fn list_chunks(
    State(state): State<AppState>,
    kb_id: Result<Path<String>, PathRejection>,
    query: Result<Query<ListChunksQuery>, QueryRejection>,
) -> Result<Json<ListChunksResponse>, AppError> {
    let kb_id = path_param(kb_id)?;
    let Query(query) = query.map_err(|rejection| AppError::BadRequest(rejection.body_text()))?;
    Ok(Json(state.engine.list_chunks(&kb_id, &query).await?))
}

async fn list_kbs(State(state): State<AppState>) -> Result<Json<ListKbsResponse>, AppError> {
    Ok(Json(state.engine.list_kbs().await?))
}

async fn list_documents(
    State(state): State<AppState>,
    kb_id: Result<Path<String>, PathRejection>,
) -> Result<Json<ListDocumentsResponse>, AppError> {
    let kb_id = path_param(kb_id)?;
    Ok(Json(state.engine.list_documents(&kb_id).await?))
}

async fn patch_chunk(
    State(state): State<AppState>,
    chunk_id: Result<Path<Uuid>, PathRejection>,
    payload: Result<Json<PatchChunkRequest>, JsonRejection>,
) -> Result<Json<PatchChunkResponse>, AppError> {
    let chunk_id = path_param(chunk_id)?;
    let request = json_body(payload)?;
    Ok(Json(state.engine.patch_chunk(chunk_id, request).await?))
}

async fn delete_document(
    State(state): State<AppState>,
    doc_id: Result<Path<String>, PathRejection>,
) -> Result<Json<DeleteDocumentResponse>, AppError> {
    let doc_id = path_param(doc_id)?;
    Ok(Json(state.engine.delete_document(&doc_id).await?))
}

#[derive(Debug, Default, Deserialize)]
struct FileDownloadQuery {
    #[serde(default)]
    download: Option<String>,
}

fn safe_file_content_type(filename: &str) -> &'static str {
    let ext = filename
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdf" => "application/pdf",
        "md" | "markdown" | "txt" => "text/plain; charset=utf-8",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _ => "application/octet-stream",
    }
}

fn content_disposition_header(filename: &str, attachment: bool) -> String {
    let mode = if attachment { "attachment" } else { "inline" };
    let ascii: String = filename
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_' | ' ') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let fallback = if ascii.trim_matches('_').is_empty() {
        "document".to_owned()
    } else {
        ascii
    };
    let mut encoded = String::with_capacity(filename.len() * 3);
    for byte in filename.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_') {
            encoded.push(*byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut encoded, "%{byte:02X}");
        }
    }
    format!("{mode}; filename=\"{fallback}\"; filename*=UTF-8''{encoded}")
}

async fn get_document_file(
    State(state): State<AppState>,
    doc_id: Result<Path<String>, PathRejection>,
    query: Result<Query<FileDownloadQuery>, QueryRejection>,
) -> Result<Response, AppError> {
    let doc_id = path_param(doc_id)?;
    let Query(query) = query.map_err(|rejection| AppError::BadRequest(rejection.body_text()))?;
    let attachment = query.download.as_deref().is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    });
    let file = state.engine.get_document_file(&doc_id).await?;
    let content_type = safe_file_content_type(&file.filename);
    let disposition = content_disposition_header(&file.filename, attachment);
    let mut response = (StatusCode::OK, file.bytes).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    if let Ok(value) = HeaderValue::from_str(&disposition) {
        headers.insert(header::CONTENT_DISPOSITION, value);
    }
    Ok(response)
}

async fn get_settings(State(state): State<AppState>) -> Json<SettingsResponse> {
    Json(state.engine.settings())
}

async fn update_settings(
    State(state): State<AppState>,
    payload: Result<Json<UpdateSettingsRequest>, JsonRejection>,
) -> Result<Json<UpdateSettingsResponse>, AppError> {
    let request = json_body(payload)?;
    Ok(Json(state.engine.update_settings(request).await?))
}
