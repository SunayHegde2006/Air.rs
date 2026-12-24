use crate::AppState;
use air_core::types::TokenId;
use air_engine::sampler::SamplingParams;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
}

fn chunk_event(
    id: &str,
    created: u64,
    model: &str,
    delta: ChatDelta,
    finish_reason: Option<&str>,
) -> Option<Event> {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason: finish_reason.map(str::to_string),
        }],
    };
    serde_json::to_string(&chunk)
        .ok()
        .map(|json| Event::default().data(json))
}

/// Streams generated chat completion tokens as OpenAI-compatible SSE chunks,
/// terminating with `data: [DONE]`.
pub fn stream_chat_completion(
    state: AppState,
    model: String,
    mut history: Vec<TokenId>,
    params: SamplingParams,
    max_tokens: usize,
    request_id: String,
    created: u64,
) -> Sse<impl Stream<Item = std::result::Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel::<Event>(32);

    tokio::spawn(async move {
        let eos_id = state.eos_token_id();
        let mut finish_reason = if max_tokens == 0 { "stop" } else { "length" };
        let mut sent_role = false;

        for _ in 0..max_tokens {
            let next_tok = {
                let mut engine = state.engine.lock().await;
                engine.step(&mut history, &params)
            };

            let tok = match next_tok {
                Ok(t) => t,
                Err(err) => {
                    tracing::warn!("SSE generation step error: {err}");
                    finish_reason = "stop";
                    break;
                }
            };

            if eos_id == Some(tok) {
                finish_reason = "stop";
                break;
            }

            let piece = state.decode_token(tok);
            let role = if !sent_role {
                sent_role = true;
                Some("assistant".to_string())
            } else {
                None
            };

            if let Some(ev) = chunk_event(
                &request_id,
                created,
                &model,
                ChatDelta {
                    role,
                    content: Some(piece),
                },
                None,
            ) {
                if tx.send(ev).await.is_err() {
                    return;
                }
            }
        }

        if !sent_role {
            if let Some(ev) = chunk_event(
                &request_id,
                created,
                &model,
                ChatDelta {
                    role: Some("assistant".to_string()),
                    content: Some(String::new()),
                },
                None,
            ) {
                if tx.send(ev).await.is_err() {
                    return;
                }
            }
        }

        if let Some(ev) = chunk_event(
            &request_id,
            created,
            &model,
            ChatDelta {
                role: None,
                content: None,
            },
            Some(finish_reason),
        ) {
            if tx.send(ev).await.is_err() {
                return;
            }
        }

        let _ = tx.send(Event::default().data("[DONE]")).await;
    });

    let stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|ev| (Ok::<Event, Infallible>(ev), rx))
    });

    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(1)))
}

/// Streams a pre-materialized list of token strings as SSE chunks ending with `[DONE]`.
pub fn stream_tokens(
    tokens: Vec<String>,
) -> Sse<impl Stream<Item = std::result::Result<Event, Infallible>>> {
    let mut events: Vec<Event> = tokens
        .into_iter()
        .enumerate()
        .filter_map(|(i, token)| {
            chunk_event(
                "chatcmpl-air-stream",
                0,
                "air-model",
                ChatDelta {
                    role: (i == 0).then(|| "assistant".to_string()),
                    content: Some(token),
                },
                None,
            )
        })
        .collect();

    if let Some(done_chunk) = chunk_event(
        "chatcmpl-air-stream",
        0,
        "air-model",
        ChatDelta {
            role: None,
            content: None,
        },
        Some("stop"),
    ) {
        events.push(done_chunk);
    }
    events.push(Event::default().data("[DONE]"));

    let stream = stream::iter(events.into_iter().map(Ok::<Event, Infallible>));
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(1)))
}
