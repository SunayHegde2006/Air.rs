use crate::handlers::{
    auth_and_rate_limit_middleware, chat_completions_handler, embeddings_handler, health_handler,
    list_models_handler, messages_handler, responses_handler,
};
use crate::{AppState, ServerConfig};
use air_engine::pipeline::ExecutionEngine;
use axum::middleware;
use axum::routing::{get, post};
use axum::Router;

/// Builds the Axum router using a default in-memory engine and open access.
pub fn create_router() -> Router {
    let config = ServerConfig::default();
    let state = AppState::with_engine(ExecutionEngine::new(32000, 1024), "air-model", &config);
    create_router_with_state(state)
}

/// Builds the Axum router wired with shared `AppState` and auth/rate-limit middleware on `/v1/*`.
pub fn create_router_with_state(state: AppState) -> Router {
    let protected_v1 = Router::new()
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/messages", post(messages_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/models", get(list_models_handler))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_and_rate_limit_middleware,
        ));

    Router::new()
        .merge(protected_v1)
        .route("/health", get(health_handler))
        .with_state(state)
}
