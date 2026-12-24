use crate::sse::stream_chat_completion;
use crate::AppState;
use air_core::ops::forward::PoolingKind;
use air_core::text::chat_template::{ChatMessage, ChatTemplateFormatter};
use air_engine::sampler::SamplingParams;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_request_id() -> String {
    let seq = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-air-{seq}")
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorResponse {
    pub error: ApiErrorDetail,
}

impl ApiErrorResponse {
    pub fn bad_request(message: impl Into<String>) -> (StatusCode, Json<Self>) {
        (
            StatusCode::BAD_REQUEST,
            Json(Self {
                error: ApiErrorDetail {
                    message: message.into(),
                    error_type: "invalid_request_error".to_string(),
                    param: None,
                    code: None,
                },
            }),
        )
    }

    pub fn unauthorized(message: impl Into<String>) -> (StatusCode, Json<Self>) {
        (
            StatusCode::UNAUTHORIZED,
            Json(Self {
                error: ApiErrorDetail {
                    message: message.into(),
                    error_type: "invalid_request_error".to_string(),
                    param: None,
                    code: Some("invalid_api_key".to_string()),
                },
            }),
        )
    }

    pub fn rate_limited(message: impl Into<String>) -> (StatusCode, Json<Self>) {
        (
            StatusCode::TOO_MANY_REQUESTS,
            Json(Self {
                error: ApiErrorDetail {
                    message: message.into(),
                    error_type: "rate_limit_exceeded".to_string(),
                    param: None,
                    code: Some("rate_limit_exceeded".to_string()),
                },
            }),
        )
    }

    pub fn internal(message: impl Into<String>) -> (StatusCode, Json<Self>) {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(Self {
                error: ApiErrorDetail {
                    message: message.into(),
                    error_type: "server_error".to_string(),
                    param: None,
                    code: None,
                },
            }),
        )
    }
}

/// Validates Bearer API keys (if configured) and applies per-key token-bucket rate limiting.
pub async fn auth_and_rate_limit_middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let t0 = std::time::Instant::now();
    let method = request.method().to_string();
    let path = request.uri().path().to_string();
    let emit = |status: u16| {
        if let Some(tx) = &state.log_tx {
            let _ = tx.try_send(crate::RequestLogEvent {
                timestamp_secs: unix_timestamp(),
                method: method.clone(),
                path: path.clone(),
                status,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
    };

    let auth_header = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    let rate_key = if state.api_keys.is_enabled() {
        match state.api_keys.validate(auth_header) {
            Some(valid_key) => valid_key.to_string(),
            None => {
                emit(StatusCode::UNAUTHORIZED.as_u16());
                return ApiErrorResponse::unauthorized("Invalid or missing Bearer API key")
                    .into_response();
            }
        }
    } else {
        auth_header.unwrap_or("anonymous").to_string()
    };

    if let Some(limiter) = &state.rate_limiter {
        if !limiter.allow(&rate_key) {
            emit(StatusCode::TOO_MANY_REQUESTS.as_u16());
            return ApiErrorResponse::rate_limited("Rate limit exceeded; retry later")
                .into_response();
        }
    }

    let resp = next.run(request).await;
    emit(resp.status().as_u16());
    resp
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatCompletionMessage>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: Option<bool>,
    pub max_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatCompletionMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

fn validate_chat_request(
    req: &ChatCompletionRequest,
) -> Result<(), (StatusCode, Json<ApiErrorResponse>)> {
    if req.model.trim().is_empty() {
        return Err(ApiErrorResponse::bad_request("'model' must not be empty"));
    }
    if req.messages.is_empty() {
        return Err(ApiErrorResponse::bad_request(
            "'messages' must contain at least one message",
        ));
    }
    if let Some(t) = req.temperature {
        if !t.is_finite() || !(0.0..=2.0).contains(&t) {
            return Err(ApiErrorResponse::bad_request(format!(
                "'temperature' must be within [0.0, 2.0], got {t}"
            )));
        }
    }
    if let Some(p) = req.top_p {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ApiErrorResponse::bad_request(format!(
                "'top_p' must be within [0.0, 1.0], got {p}"
            )));
        }
    }
    Ok(())
}

fn format_messages_prompt(model_type: &str, messages: &[ChatCompletionMessage]) -> String {
    let chat_msgs: Vec<ChatMessage> = messages
        .iter()
        .map(|m| ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect();
    ChatTemplateFormatter::format_for_model(model_type, &chat_msgs, None).unwrap_or_else(|_| {
        messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n")
    })
}

pub async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if let Err(err) = validate_chat_request(&req) {
        return err.into_response();
    }

    let prompt = format_messages_prompt(&state.chat_model_type, &req.messages);
    let mut history = match state.encode_text(&prompt) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => vec![1.min((state.vocab_size.saturating_sub(1)) as u32)],
        Err(e) => return ApiErrorResponse::internal(e.to_string()).into_response(),
    };
    let prompt_tokens = history.len();

    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_p: req.top_p.unwrap_or(0.9),
        ..Default::default()
    };
    let max_toks = req.max_tokens.unwrap_or(16).min(1024);
    let request_id = next_request_id();
    let created = unix_timestamp();

    if req.stream == Some(true) {
        return stream_chat_completion(
            state, req.model, history, params, max_toks, request_id, created,
        )
        .into_response();
    }

    let eos_id = state.eos_token_id();
    let mut completion_tokens = 0usize;
    let mut finish_reason = if max_toks == 0 { "stop" } else { "length" };
    let mut content = String::new();

    {
        let mut engine = state.engine.lock().await;
        for _ in 0..max_toks {
            match engine.step(&mut history, &params) {
                Ok(tok) => {
                    if eos_id == Some(tok) {
                        finish_reason = "stop";
                        break;
                    }
                    content.push_str(&state.decode_token(tok));
                    completion_tokens += 1;
                }
                Err(e) => return ApiErrorResponse::internal(e.to_string()).into_response(),
            }
        }
    }

    let response = ChatCompletionResponse {
        id: request_id,
        object: "chat.completion".to_string(),
        created,
        model: req.model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant".to_string(),
                content,
            },
            finish_reason: finish_reason.to_string(),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    };

    Json(response).into_response()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Array(Vec<String>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub pooling: Option<String>,
    #[serde(default = "default_true")]
    pub normalize: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

fn parse_pooling(
    pooling: Option<&str>,
) -> Result<PoolingKind, (StatusCode, Json<ApiErrorResponse>)> {
    match pooling.map(str::to_ascii_lowercase).as_deref() {
        None | Some("mean") => Ok(PoolingKind::Mean),
        Some("cls") => Ok(PoolingKind::Cls),
        Some("last") => Ok(PoolingKind::Last),
        Some(other) => Err(ApiErrorResponse::bad_request(format!(
            "unsupported pooling '{other}': expected 'mean', 'cls', or 'last'"
        ))),
    }
}

pub async fn embeddings_handler(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingRequest>,
) -> Response {
    if req.model.trim().is_empty() {
        return ApiErrorResponse::bad_request("'model' must not be empty").into_response();
    }
    if let Some(fmt) = req.encoding_format.as_deref() {
        if !fmt.eq_ignore_ascii_case("float") {
            return ApiErrorResponse::bad_request(format!(
                "unsupported encoding_format '{fmt}': only 'float' is supported"
            ))
            .into_response();
        }
    }

    let pooling = match parse_pooling(req.pooling.as_deref()) {
        Ok(p) => p,
        Err(err) => return err.into_response(),
    };

    let inputs = match req.input {
        EmbeddingInput::Single(s) => vec![s],
        EmbeddingInput::Array(arr) => arr,
    };
    if inputs.is_empty() {
        return ApiErrorResponse::bad_request("'input' must not be empty").into_response();
    }

    let mut tokenized = Vec::with_capacity(inputs.len());
    let mut prompt_tokens = 0usize;
    for (idx, text) in inputs.iter().enumerate() {
        let tokens = match state.encode_text(text) {
            Ok(t) if !t.is_empty() => t,
            Ok(_) => {
                return ApiErrorResponse::bad_request(format!(
                    "'input' at index {idx} must not be empty"
                ))
                .into_response();
            }
            Err(e) => return ApiErrorResponse::internal(e.to_string()).into_response(),
        };
        prompt_tokens += tokens.len();
        tokenized.push(tokens);
    }

    let mut data = Vec::with_capacity(tokenized.len());
    {
        let mut engine = state.engine.lock().await;
        for (index, tokens) in tokenized.iter().enumerate() {
            match engine.embed(tokens, pooling, req.normalize) {
                Ok(embedding) => data.push(EmbeddingData {
                    object: "embedding".to_string(),
                    index,
                    embedding,
                }),
                Err(e) => return ApiErrorResponse::internal(e.to_string()).into_response(),
            }
        }
    }

    Json(EmbeddingResponse {
        object: "list".to_string(),
        data,
        model: req.model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
    .into_response()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListModelsResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

pub async fn list_models_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(ListModelsResponse {
        object: "list".to_string(),
        data: vec![ModelObject {
            id: state.model_name.clone(),
            object: "model".to_string(),
            created: unix_timestamp(),
            owned_by: "air-rs".to_string(),
        }],
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub model: String,
    pub tls_enabled: bool,
    pub uptime_seconds: u64,
}

pub async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(HealthResponse {
        status: "ok".to_string(),
        model: state.model_name.clone(),
        tls_enabled: state.tls_enabled,
        uptime_seconds: state.start_time.elapsed().as_secs(),
    })
}

async fn run_generation_sync(
    state: &AppState,
    messages: &[ChatCompletionMessage],
    temperature: f32,
    top_p: f32,
    max_toks: usize,
) -> Result<(String, usize, usize, &'static str), (StatusCode, Json<ApiErrorResponse>)> {
    let prompt = format_messages_prompt(&state.chat_model_type, messages);
    let mut history = match state.encode_text(&prompt) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => vec![1.min((state.vocab_size.saturating_sub(1)) as u32)],
        Err(e) => return Err(ApiErrorResponse::internal(e.to_string())),
    };
    let prompt_tokens = history.len();
    let params = SamplingParams {
        temperature,
        top_p,
        ..Default::default()
    };
    let eos_id = state.eos_token_id();
    let mut completion_tokens = 0usize;
    let mut finish_reason = if max_toks == 0 { "stop" } else { "length" };
    let mut content = String::new();
    let mut engine = state.engine.lock().await;
    for _ in 0..max_toks {
        match engine.step(&mut history, &params) {
            Ok(tok) => {
                if eos_id == Some(tok) {
                    finish_reason = "stop";
                    break;
                }
                content.push_str(&state.decode_token(tok));
                completion_tokens += 1;
            }
            Err(e) => return Err(ApiErrorResponse::internal(e.to_string())),
        }
    }
    Ok((content, prompt_tokens, completion_tokens, finish_reason))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum TextOrBlocks {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

impl TextOrBlocks {
    fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Blocks(bs) => bs
                .into_iter()
                .filter_map(|v| {
                    v.get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMsg {
    pub role: String,
    pub content: TextOrBlocks,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    #[serde(default)]
    pub system: Option<TextOrBlocks>,
    pub messages: Vec<AnthropicMsg>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
}

/// Anthropic Messages API adapter (`POST /v1/messages`) for Claude Code & Anthropic clients.
pub async fn messages_handler(
    State(state): State<AppState>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    if req.messages.is_empty() {
        return ApiErrorResponse::bad_request("'messages' must not be empty").into_response();
    }
    let mut msgs = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        let s = sys.into_text();
        if !s.is_empty() {
            msgs.push(ChatCompletionMessage {
                role: "system".to_string(),
                content: s,
            });
        }
    }
    for m in req.messages {
        msgs.push(ChatCompletionMessage {
            role: m.role,
            content: m.content.into_text(),
        });
    }
    let max_toks = req.max_tokens.unwrap_or(64).min(1024);
    match run_generation_sync(
        &state,
        &msgs,
        req.temperature.unwrap_or(0.7),
        req.top_p.unwrap_or(0.9),
        max_toks,
    )
    .await
    {
        Ok((text, in_tok, out_tok, finish)) => {
            let stop_reason = if finish == "stop" {
                "end_turn"
            } else {
                "max_tokens"
            };
            Json(serde_json::json!({
                "id": format!("msg_air_{}", REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed)),
                "type": "message",
                "role": "assistant",
                "model": req.model,
                "content": [{ "type": "text", "text": text }],
                "stop_reason": stop_reason,
                "stop_sequence": serde_json::Value::Null,
                "usage": { "input_tokens": in_tok, "output_tokens": out_tok }
            }))
            .into_response()
        }
        Err(err) => err.into_response(),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    #[serde(default)]
    pub instructions: Option<String>,
    pub input: serde_json::Value,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
}

/// OpenAI Responses API adapter (`POST /v1/responses`) for Codex CLI & Responses clients.
pub async fn responses_handler(
    State(state): State<AppState>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let mut msgs = Vec::new();
    if let Some(inst) = req.instructions.filter(|s| !s.is_empty()) {
        msgs.push(ChatCompletionMessage {
            role: "system".to_string(),
            content: inst,
        });
    }
    match req.input {
        serde_json::Value::String(s) => msgs.push(ChatCompletionMessage {
            role: "user".to_string(),
            content: s,
        }),
        serde_json::Value::Array(arr) => {
            for item in arr {
                let role = item
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = match item.get("content") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(serde_json::Value::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                };
                if !content.is_empty() {
                    msgs.push(ChatCompletionMessage { role, content });
                }
            }
        }
        _ => {}
    }
    if msgs.is_empty() {
        return ApiErrorResponse::bad_request("'input' must not be empty").into_response();
    }
    let max_toks = req.max_output_tokens.unwrap_or(64).min(1024);
    match run_generation_sync(
        &state,
        &msgs,
        req.temperature.unwrap_or(0.7),
        req.top_p.unwrap_or(0.9),
        max_toks,
    )
    .await
    {
        Ok((text, in_tok, out_tok, _)) => {
            let seq = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            Json(serde_json::json!({
                "id": format!("resp_air_{seq}"),
                "object": "response",
                "created_at": unix_timestamp(),
                "status": "completed",
                "model": req.model,
                "output_text": text,
                "output": [{
                    "id": format!("msg_air_{seq}"),
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{ "type": "output_text", "text": text, "annotations": [] }]
                }],
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok
                }
            }))
            .into_response()
        }
        Err(err) => err.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_messages_prompt_uses_model_chat_template() {
        let msgs = vec![ChatCompletionMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let llama = format_messages_prompt("llama", &msgs);
        assert!(llama.starts_with("<|begin_of_text|>"));
        assert!(llama.contains("<|start_header_id|>user<|end_header_id|>"));

        let qwen = format_messages_prompt("qwen3_5", &msgs);
        assert!(qwen.starts_with("<|im_start|>user\nhi<|im_end|>"));

        let gemma = format_messages_prompt("gemma3", &msgs);
        assert!(gemma.starts_with("<start_of_turn>user\nhi<end_of_turn>"));
    }
}
