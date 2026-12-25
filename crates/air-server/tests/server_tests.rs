use air_core::tokenizer::Tokenizer;
use air_core::types::TokenId;
use air_engine::pipeline::ExecutionEngine;
use air_server::{
    create_router_with_state, load_tls_config, parse_pem_blocks, serve_with_listener, AppState,
    ChatCompletionMessage, ChatCompletionResponse, EmbeddingResponse, HealthResponse,
    ListModelsResponse, ServerConfig,
};
use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use rustls::pki_types::ServerName;
use rustls::RootCertStore;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::TlsConnector;
use tower::ServiceExt;

struct WordTokenizer {
    eos: TokenId,
}

impl Tokenizer for WordTokenizer {
    fn encode(
        &self,
        text: &str,
        _add_special_tokens: bool,
    ) -> air_core::error::Result<Vec<TokenId>> {
        let mut out: Vec<TokenId> = text.bytes().map(|b| (b as TokenId) % 250 + 3).collect();
        if out.is_empty() && !text.is_empty() {
            out.push(3);
        }
        Ok(out)
    }

    fn decode(&self, tokens: &[TokenId]) -> air_core::error::Result<String> {
        Ok(tokens
            .iter()
            .filter(|&&t| t != self.eos)
            .map(|t| format!("w{t} "))
            .collect())
    }

    fn vocab_size(&self) -> usize {
        256
    }

    fn bos_token_id(&self) -> Option<TokenId> {
        Some(1)
    }

    fn eos_token_id(&self) -> Option<TokenId> {
        Some(self.eos)
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "air_server_test_{}_{}_{}",
            prefix,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_state(config: &ServerConfig, model_name: &str) -> AppState {
    let engine = ExecutionEngine::new(256, 128);
    AppState::with_engine(engine, model_name, config)
        .with_tokenizer(Arc::new(WordTokenizer { eos: 255 }))
}

async fn body_bytes(body: Body) -> Vec<u8> {
    body.collect()
        .await
        .expect("collect body")
        .to_bytes()
        .to_vec()
}

#[tokio::test]
async fn health_and_dynamic_models_endpoint() {
    let cfg = ServerConfig {
        tls_cert: Some(PathBuf::from("cert.pem")),
        tls_key: Some(PathBuf::from("key.pem")),
        ..Default::default()
    };
    let app = create_router_with_state(test_state(&cfg, "qwen3-4b-test"));

    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let health: HealthResponse =
        serde_json::from_slice(&body_bytes(health_res.into_body()).await).unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, "qwen3-4b-test");
    assert!(health.tls_enabled);

    let models_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_res.status(), StatusCode::OK);
    let models: ListModelsResponse =
        serde_json::from_slice(&body_bytes(models_res.into_body()).await).unwrap();
    assert_eq!(models.object, "list");
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "qwen3-4b-test");
}

#[tokio::test]
async fn chat_completions_non_streaming_and_validation() {
    let cfg = ServerConfig::default();
    let app = create_router_with_state(test_state(&cfg, "air-chat"));

    let payload = json!({
        "model": "air-chat",
        "messages": [{"role": "user", "content": "Hello Air.rs"}],
        "temperature": 0.0,
        "top_p": 0.95,
        "max_tokens": 5,
        "stream": false
    });

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let parsed: ChatCompletionResponse =
        serde_json::from_slice(&body_bytes(res.into_body()).await).unwrap();
    assert_eq!(parsed.object, "chat.completion");
    assert_eq!(parsed.model, "air-chat");
    assert_eq!(parsed.choices.len(), 1);
    assert_eq!(parsed.choices[0].message.role, "assistant");
    assert!(!parsed.choices[0].message.content.is_empty());
    assert!(parsed.usage.prompt_tokens > 0);
    assert_eq!(parsed.usage.completion_tokens, 5);
    assert_eq!(
        parsed.usage.total_tokens,
        parsed.usage.prompt_tokens + parsed.usage.completion_tokens
    );

    // Invalid temperature -> 400
    let bad = json!({
        "model": "air-chat",
        "messages": [ChatCompletionMessage { role: "user".into(), content: "hi".into() }],
        "temperature": 2.5
    });
    let bad_res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(bad.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn chat_completions_sse_stream() {
    let cfg = ServerConfig::default();
    let app = create_router_with_state(test_state(&cfg, "air-stream"));

    let payload = json!({
        "model": "air-stream",
        "messages": [{"role": "user", "content": "Stream tokens please"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": true
    });

    let res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let content_type = res
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.starts_with("text/event-stream"),
        "unexpected content-type: {content_type}"
    );

    let raw = String::from_utf8(body_bytes(res.into_body()).await).unwrap();
    let data_lines: Vec<&str> = raw
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    assert!(
        data_lines.len() >= 3,
        "expected token chunks + stop chunk + [DONE], got: {raw}"
    );
    assert_eq!(data_lines.last().copied(), Some("[DONE]"));

    let mut parsed_chunks = Vec::new();
    for line in &data_lines[..data_lines.len() - 1] {
        let v: serde_json::Value = serde_json::from_str(line).expect("valid chunk json");
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["model"], "air-stream");
        parsed_chunks.push(v);
    }
    assert!(parsed_chunks
        .iter()
        .any(|c| c["choices"][0]["delta"]["role"] == "assistant"));
    assert!(parsed_chunks
        .iter()
        .any(|c| c["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty())));
    assert!(parsed_chunks.last().unwrap()["choices"][0]["finish_reason"].is_string());
}

#[tokio::test]
async fn embeddings_single_and_batch_with_pooling_and_normalization() {
    let cfg = ServerConfig::default();
    let app = create_router_with_state(test_state(&cfg, "air-embed"));

    // Single normalized mean-pooled embedding
    let single_req = json!({
        "model": "air-embed",
        "input": "hello vector world",
        "pooling": "mean",
        "normalize": true
    });
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(single_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let parsed: EmbeddingResponse =
        serde_json::from_slice(&body_bytes(res.into_body()).await).unwrap();
    assert_eq!(parsed.object, "list");
    assert_eq!(parsed.data.len(), 1);
    assert_eq!(parsed.data[0].object, "embedding");
    assert_eq!(parsed.data[0].index, 0);
    assert!(!parsed.data[0].embedding.is_empty());
    let l2: f32 = parsed.data[0]
        .embedding
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    assert!((l2 - 1.0).abs() < 1e-4, "expected unit L2 norm, got {l2}");
    assert!(parsed.usage.prompt_tokens > 0);

    // Batch unnormalized last-token pooling
    let batch_req = json!({
        "model": "air-embed",
        "input": ["first sentence", "second sentence"],
        "pooling": "last",
        "normalize": false,
        "encoding_format": "float"
    });
    let batch_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(batch_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(batch_res.status(), StatusCode::OK);
    let batch: EmbeddingResponse =
        serde_json::from_slice(&body_bytes(batch_res.into_body()).await).unwrap();
    assert_eq!(batch.data.len(), 2);
    assert_eq!(batch.data[0].index, 0);
    assert_eq!(batch.data[1].index, 1);
    assert_ne!(batch.data[0].embedding, batch.data[1].embedding);

    // Invalid pooling -> 400
    let bad_req = json!({
        "model": "air-embed",
        "input": "hello",
        "pooling": "max"
    });
    let bad_res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(bad_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn api_key_auth_and_rate_limiting() {
    let cfg = ServerConfig {
        api_keys: vec!["sk-valid-key".to_string()],
        rate_limit_rpm: Some(2),
        ..Default::default()
    };
    let app = create_router_with_state(test_state(&cfg, "air-secure"));

    // Missing Authorization -> 401
    let unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Wrong key -> 401
    let wrong = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .header(header::AUTHORIZATION, "Bearer sk-wrong")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

    // Valid key: first 2 succeed, 3rd hits rate limit (429)
    for expected in [
        StatusCode::OK,
        StatusCode::OK,
        StatusCode::TOO_MANY_REQUESTS,
    ] {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, "Bearer sk-valid-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), expected);
    }

    // /health stays accessible without API key
    let health = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
}

#[tokio::test]
async fn model_dir_loading_and_partial_tls_rejected() {
    let tmp = TempDirGuard::new("model");
    let cfg_json = json!({
        "model_type": "llama",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true
    });
    std::fs::write(tmp.0.join("config.json"), cfg_json.to_string()).unwrap();

    // Minimal valid safetensors file with embed_tokens and model.norm weights
    let mut header_map = serde_json::Map::new();
    let emb_bytes = 16 * 8 * 4;
    let norm_bytes = 8 * 4;
    header_map.insert(
        "model.embed_tokens.weight".into(),
        json!({"dtype": "F32", "shape": [16, 8], "data_offsets": [0, emb_bytes]}),
    );
    header_map.insert(
        "model.norm.weight".into(),
        json!({"dtype": "F32", "shape": [8], "data_offsets": [emb_bytes, emb_bytes + norm_bytes]}),
    );
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut st_buf = Vec::new();
    st_buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_buf.extend_from_slice(&header_bytes);
    let mut weights = vec![0.1f32; 16 * 8];
    weights.extend(vec![1.0f32; 8]);
    for w in weights {
        st_buf.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(tmp.0.join("model.safetensors"), &st_buf).unwrap();

    let mut vocab = HashMap::new();
    vocab.insert("hello".to_string(), 1u32);
    vocab.insert("world".to_string(), 2u32);
    let tok_json = json!({
        "model": {
            "vocab": vocab,
            "merges": []
        }
    });
    std::fs::write(tmp.0.join("tokenizer.json"), tok_json.to_string()).unwrap();

    let mut srv_cfg = ServerConfig::new(0);
    srv_cfg.model_path = Some(tmp.0.clone());
    let state = AppState::from_config(&srv_cfg).expect("load model dir");
    assert_eq!(state.vocab_size, 16);
    assert!(state.tokenizer.is_some());

    // Partial TLS config must error cleanly
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut bad_tls = ServerConfig::new(0);
    bad_tls.tls_cert = Some(tmp.0.join("missing.pem"));
    let err = serve_with_listener(listener, bad_tls).await.unwrap_err();
    assert!(err.to_string().contains("tls_cert and tls_key"));
}

#[tokio::test]
async fn real_tls_handshake_and_https_requests() {
    let tmp = TempDirGuard::new("tls");
    let cert_path = tmp.0.join("cert.pem");
    let key_path = tmp.0.join("key.pem");

    let status = Command::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            key_path.to_str().unwrap(),
            "-out",
            cert_path.to_str().unwrap(),
            "-days",
            "30",
            "-nodes",
            "-subj",
            "/CN=localhost",
            "-addext",
            "basicConstraints=critical,CA:FALSE",
            "-addext",
            "keyUsage=critical,digitalSignature,keyEncipherment",
            "-addext",
            "extendedKeyUsage=serverAuth",
            "-addext",
            "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ])
        .output()
        .expect("run openssl");
    assert!(
        status.status.success(),
        "openssl failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );

    let cert_pem = std::fs::read_to_string(&cert_path).unwrap();
    let parsed_blocks = parse_pem_blocks(&cert_pem).unwrap();
    assert_eq!(parsed_blocks.len(), 1);
    assert_eq!(parsed_blocks[0].0, "CERTIFICATE");

    // Verify load_tls_config parses PEM files cleanly
    let _server_tls = load_tls_config(&cert_path, &key_path).expect("load tls config");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let mut cfg = ServerConfig::new(addr.port());
    cfg.tls_cert = Some(cert_path.clone());
    cfg.tls_key = Some(key_path.clone());
    cfg.api_keys = vec!["sk-tls-secret".to_string()];

    let server_handle = tokio::spawn(async move {
        let _ = serve_with_listener(listener, cfg).await;
    });

    // Build rustls client trusting our generated cert
    let mut roots = RootCertStore::empty();
    let (_, cert_der) = parsed_blocks.into_iter().next().unwrap();
    roots
        .add(rustls::pki_types::CertificateDer::from(cert_der))
        .unwrap();

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let client_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();

    let connector = TlsConnector::from(Arc::new(client_cfg));
    let tcp = TcpStream::connect(addr).await.expect("connect TCP");
    let server_name = ServerName::try_from("localhost").unwrap();
    let mut tls_stream = connector
        .connect(server_name, tcp)
        .await
        .expect("TLS handshake");

    // Send authenticated HTTPS GET /v1/models request
    let req_bytes = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-tls-secret\r\nConnection: close\r\n\r\n";
    tls_stream.write_all(req_bytes).await.unwrap();
    tls_stream.flush().await.unwrap();

    let mut resp = Vec::new();
    tls_stream.read_to_end(&mut resp).await.unwrap();
    let resp_str = String::from_utf8_lossy(&resp);
    assert!(
        resp_str.starts_with("HTTP/1.1 200 OK"),
        "unexpected TLS HTTP response: {resp_str}"
    );
    assert!(
        resp_str.contains("air-model"),
        "expected model id in TLS response body: {resp_str}"
    );

    server_handle.abort();
}

#[tokio::test]
async fn latest_fixture_bonsai25_e2e_models_and_chat_completions() {
    let fixture_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/bonsai25");
    let mut cfg = ServerConfig::new(0);
    cfg.model_path = Some(fixture_dir);

    let state = AppState::from_config(&cfg).expect("load bonsai25 fixture into AppState");
    assert_eq!(state.model_name, "bonsai25");
    assert_eq!(state.vocab_size, 256);
    assert_eq!(state.chat_model_type, "qwen3_8");

    let app = create_router_with_state(state);

    let models_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_res.status(), StatusCode::OK);
    let models: ListModelsResponse =
        serde_json::from_slice(&body_bytes(models_res.into_body()).await).unwrap();
    assert_eq!(models.object, "list");
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "bonsai25");

    let chat_req = json!({
        "model": "bonsai25",
        "messages": [{"role": "user", "content": "Hello Bonsai 2.5"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": false
    });
    let chat_res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(chat_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_res.status(), StatusCode::OK);
    let parsed: ChatCompletionResponse =
        serde_json::from_slice(&body_bytes(chat_res.into_body()).await).unwrap();
    assert_eq!(parsed.object, "chat.completion");
    assert_eq!(parsed.model, "bonsai25");
    assert_eq!(parsed.choices.len(), 1);
    assert_eq!(parsed.choices[0].message.role, "assistant");
    assert!(!parsed.choices[0].message.content.is_empty());
    assert!(parsed.usage.prompt_tokens > 0);
    assert!(parsed.usage.completion_tokens >= 1 && parsed.usage.completion_tokens <= 4);
    assert_eq!(
        parsed.usage.total_tokens,
        parsed.usage.prompt_tokens + parsed.usage.completion_tokens
    );
}

#[tokio::test]
async fn anthropic_messages_and_openai_responses_routes() {
    let cfg = ServerConfig::default();
    let state = test_state(&cfg, "air-compat");

    // 1. Anthropic Messages API (Claude Code)
    let app = create_router_with_state(state.clone());
    let msg_req = json!({
        "model": "air-compat",
        "system": "Be brief.",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello Claude Code"}]}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(msg_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body: serde_json::Value =
        serde_json::from_slice(&body_bytes(res.into_body()).await).unwrap();
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert!(body["content"][0]["text"].is_string());
    assert!(body["usage"]["output_tokens"].as_u64().unwrap() >= 1);

    // 2. OpenAI Responses API (Codex CLI)
    let app2 = create_router_with_state(state);
    let resp_req = json!({
        "model": "air-compat",
        "instructions": "Be brief.",
        "input": "Hello Codex CLI",
        "max_output_tokens": 4,
        "temperature": 0.0
    });
    let res2 = app2
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(resp_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res2.status(), StatusCode::OK);
    let body2: serde_json::Value =
        serde_json::from_slice(&body_bytes(res2.into_body()).await).unwrap();
    assert_eq!(body2["object"], "response");
    assert_eq!(body2["status"], "completed");
    assert!(body2["output_text"].is_string());
    assert!(body2["usage"]["total_tokens"].as_u64().unwrap() >= 1);
}
