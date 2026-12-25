pub mod handlers;
pub mod router;
pub mod sse;

pub use handlers::*;
pub use router::*;
pub use sse::*;

use air_core::arch::primitives::{resolve_model_type, unwrap_text_config};
use air_core::error::{AirError, Result};
use air_core::model::{GgufFile, GgufValue};
use air_core::tokenizer::{load_hf_tokenizer, Tokenizer};
use air_core::types::TokenId;
use air_engine::pipeline::ExecutionEngine;
use rustls_pki_types::{
    CertificateDer, PrivateKeyDer, PrivatePkcs1KeyDer, PrivatePkcs8KeyDer, PrivateSec1KeyDer,
};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use tokio_rustls::server::TlsStream;
use tokio_rustls::TlsAcceptor;

/// Configuration for starting the Air.rs HTTP/HTTPS server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub port: u16,
    pub model_path: Option<PathBuf>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub api_keys: Vec<String>,
    pub rate_limit_rpm: Option<u32>,
}

impl ServerConfig {
    pub fn new(port: u16) -> Self {
        Self {
            port,
            model_path: None,
            tls_cert: None,
            tls_key: None,
            api_keys: Vec::new(),
            rate_limit_rpm: None,
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self::new(8080)
    }
}

/// Bearer API key store. Empty store means authentication is disabled.
#[derive(Debug, Default, Clone)]
pub struct ApiKeyStore {
    keys: HashSet<String>,
}

impl ApiKeyStore {
    pub fn new(keys: impl IntoIterator<Item = String>) -> Self {
        let keys = keys
            .into_iter()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .collect();
        Self { keys }
    }

    pub fn is_enabled(&self) -> bool {
        !self.keys.is_empty()
    }

    /// Validates an `Authorization: Bearer <token>` header value.
    /// Returns the matched key when valid.
    pub fn validate<'a>(&self, auth_header: Option<&'a str>) -> Option<&'a str> {
        let header = auth_header?.trim();
        let token = header
            .strip_prefix("Bearer ")
            .or_else(|| header.strip_prefix("bearer "))?
            .trim();
        if self.keys.contains(token) {
            Some(token)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
struct TokenBucket {
    tokens: f64,
    last_refill: Instant,
}

/// Per-key token-bucket rate limiter configured in requests per minute (RPM).
#[derive(Debug)]
pub struct RateLimiter {
    capacity: f64,
    refill_per_sec: f64,
    buckets: Mutex<HashMap<String, TokenBucket>>,
}

impl RateLimiter {
    pub fn new(rpm: u32) -> Self {
        let rpm_f = (rpm.max(1)) as f64;
        Self {
            capacity: rpm_f,
            refill_per_sec: rpm_f / 60.0,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Attempts to consume one request token for `key`.
    pub fn allow(&self, key: &str) -> bool {
        let now = Instant::now();
        let mut buckets = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = buckets.entry(key.to_string()).or_insert(TokenBucket {
            tokens: self.capacity,
            last_refill: now,
        });
        let elapsed = now
            .saturating_duration_since(bucket.last_refill)
            .as_secs_f64();
        if elapsed > 0.0 {
            bucket.tokens = (bucket.tokens + elapsed * self.refill_per_sec).min(self.capacity);
            bucket.last_refill = now;
        }
        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

/// Structured request log emitted by the embedded HTTP/HTTPS server for TUI/telemetry tails.
#[derive(Debug, Clone)]
pub struct RequestLogEvent {
    pub timestamp_secs: u64,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub latency_ms: f64,
}

/// Shared application state passed through Axum `State`.
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<AsyncMutex<ExecutionEngine>>,
    pub tokenizer: Option<Arc<dyn Tokenizer>>,
    pub model_name: String,
    pub chat_model_type: String,
    pub vocab_size: usize,
    pub api_keys: Arc<ApiKeyStore>,
    pub rate_limiter: Option<Arc<RateLimiter>>,
    pub tls_enabled: bool,
    pub start_time: Instant,
    pub log_tx: Option<mpsc::Sender<RequestLogEvent>>,
}

fn detect_dir_model_type(dir: &Path) -> String {
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return "auto".to_string();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return "auto".to_string();
    };
    let Some(root) = val.as_object() else {
        return "auto".to_string();
    };
    let (text, root) = unwrap_text_config(root);
    resolve_model_type(text, root)
}

impl AppState {
    pub fn from_config(config: &ServerConfig) -> Result<Self> {
        let (engine, tokenizer, model_name, chat_model_type) = match &config.model_path {
            Some(path) => {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("air-model")
                    .to_string();
                let is_gguf = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
                if is_gguf {
                    let mut eng = ExecutionEngine::from_gguf_packed(path)?;
                    eng.load_placement_overrides_default();
                    let (tok, arch) = match GgufFile::open(path) {
                        Ok(gguf) => {
                            let arch = match gguf.metadata.get("general.architecture") {
                                Some(GgufValue::String(s)) => s.clone(),
                                _ => name.clone(),
                            };
                            (gguf.extract_tokenizer().map(Arc::from), arch)
                        }
                        Err(_) => (None, name.clone()),
                    };
                    (eng, tok, name, arch)
                } else if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".uqe.json"))
                {
                    let (eng, arch) = ExecutionEngine::from_uqe_manifest(path)?;
                    let tok = path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .and_then(load_hf_tokenizer)
                        .map(Arc::from);
                    (eng, tok, name, arch)
                } else {
                    let mut eng = ExecutionEngine::from_model_dir(path)?;
                    eng.load_placement_overrides_default();
                    let tok = load_hf_tokenizer(path).map(Arc::from);
                    let arch = detect_dir_model_type(path);
                    (eng, tok, name, arch)
                }
            }
            None => (
                ExecutionEngine::new(32000, 1024),
                None,
                "air-model".to_string(),
                "auto".to_string(),
            ),
        };

        let mut state = Self::with_engine(engine, model_name, config);
        state.tokenizer = tokenizer;
        state.chat_model_type = chat_model_type;
        Ok(state)
    }

    pub fn with_engine(
        engine: ExecutionEngine,
        model_name: impl Into<String>,
        config: &ServerConfig,
    ) -> Self {
        let model_name = model_name.into();
        let vocab_size = engine.forward_engine().config.vocab_size.max(1);
        let tls_enabled = config.tls_cert.is_some() && config.tls_key.is_some();
        Self {
            engine: Arc::new(AsyncMutex::new(engine)),
            tokenizer: None,
            chat_model_type: model_name.clone(),
            model_name,
            vocab_size,
            api_keys: Arc::new(ApiKeyStore::new(config.api_keys.iter().cloned())),
            rate_limiter: config
                .rate_limit_rpm
                .map(|rpm| Arc::new(RateLimiter::new(rpm))),
            tls_enabled,
            start_time: Instant::now(),
            log_tx: None,
        }
    }

    pub fn with_log_sender(mut self, log_tx: mpsc::Sender<RequestLogEvent>) -> Self {
        self.log_tx = Some(log_tx);
        self
    }

    pub fn with_chat_model_type(mut self, model_type: impl Into<String>) -> Self {
        self.chat_model_type = model_type.into();
        self
    }

    pub fn with_tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        self.vocab_size = tokenizer.vocab_size().max(self.vocab_size).max(1);
        self.tokenizer = Some(tokenizer);
        self
    }

    pub fn encode_text(&self, text: &str) -> Result<Vec<TokenId>> {
        if let Some(tok) = &self.tokenizer {
            let mut ids = tok.encode(text, true)?;
            if ids.is_empty() && !text.is_empty() {
                ids.push(1.min((self.vocab_size - 1) as TokenId));
            }
            return Ok(ids);
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let max_id = self.vocab_size.max(1) as u32;
        Ok(text.bytes().map(|b| ((b as u32) + 3) % max_id).collect())
    }

    pub fn decode_token(&self, token: TokenId) -> String {
        if let Some(tok) = &self.tokenizer {
            if let Ok(decoded) = tok.decode(&[token]) {
                return decoded;
            }
        }
        format!("token_{token} ")
    }

    pub fn eos_token_id(&self) -> Option<TokenId> {
        self.tokenizer.as_ref().and_then(|t| t.eos_token_id())
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let cleaned: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !cleaned.len().is_multiple_of(4) {
        return Err(AirError::Config("invalid base64 length in PEM".into()));
    }
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.as_chunks::<4>().0 {
        let a =
            val(chunk[0]).ok_or_else(|| AirError::Config("invalid base64 char in PEM".into()))?;
        let b =
            val(chunk[1]).ok_or_else(|| AirError::Config("invalid base64 char in PEM".into()))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])
                .ok_or_else(|| AirError::Config("invalid base64 char in PEM".into()))?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])
                    .ok_or_else(|| AirError::Config("invalid base64 char in PEM".into()))?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err(AirError::Config("invalid base64 padding in PEM".into()));
        }
    }
    Ok(out)
}

pub fn parse_pem_blocks(pem: &str) -> Result<Vec<(String, Vec<u8>)>> {
    let mut blocks = Vec::new();
    let mut current_label: Option<String> = None;
    let mut current_b64 = String::new();

    for raw_line in pem.lines() {
        let line = raw_line.trim();
        if let Some(label) = line
            .strip_prefix("-----BEGIN ")
            .and_then(|rest| rest.strip_suffix("-----"))
        {
            if current_label.is_some() {
                return Err(AirError::Config("nested BEGIN block in PEM".into()));
            }
            current_label = Some(label.trim().to_string());
            current_b64.clear();
            continue;
        }
        if let Some(label) = line
            .strip_prefix("-----END ")
            .and_then(|rest| rest.strip_suffix("-----"))
        {
            let expected = current_label
                .take()
                .ok_or_else(|| AirError::Config("unexpected END block in PEM".into()))?;
            if expected != label.trim() {
                return Err(AirError::Config(format!(
                    "mismatched PEM footer: expected {expected}, got {}",
                    label.trim()
                )));
            }
            blocks.push((expected, decode_base64(&current_b64)?));
            current_b64.clear();
            continue;
        }
        if current_label.is_some() {
            current_b64.push_str(line);
        }
    }

    if let Some(unclosed) = current_label {
        return Err(AirError::Config(format!("unclosed PEM block: {unclosed}")));
    }
    Ok(blocks)
}

/// Loads a rustls `ServerConfig` from PEM-encoded certificate and private key files.
pub fn load_tls_config(cert_path: &Path, key_path: &Path) -> Result<Arc<rustls::ServerConfig>> {
    let cert_pem = std::fs::read_to_string(cert_path)?;
    let key_pem = std::fs::read_to_string(key_path)?;

    let certs: Vec<CertificateDer<'static>> = parse_pem_blocks(&cert_pem)?
        .into_iter()
        .filter(|(label, _)| label == "CERTIFICATE")
        .map(|(_, der)| CertificateDer::from(der))
        .collect();
    if certs.is_empty() {
        return Err(AirError::Config(format!(
            "no CERTIFICATE block found in {}",
            cert_path.display()
        )));
    }

    let key = parse_pem_blocks(&key_pem)?
        .into_iter()
        .find_map(|(label, der)| match label.as_str() {
            "PRIVATE KEY" => Some(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(der))),
            "RSA PRIVATE KEY" => Some(PrivateKeyDer::Pkcs1(PrivatePkcs1KeyDer::from(der))),
            "EC PRIVATE KEY" => Some(PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(der))),
            _ => None,
        })
        .ok_or_else(|| {
            AirError::Config(format!(
                "no private key block found in {}",
                key_path.display()
            ))
        })?;

    #[allow(deprecated)]
    // rustls 0.23.49 deprecated ring provider; keep ring to avoid pulling aws-lc-rs C deps in v2.1.0.
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut tls_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| AirError::Config(format!("TLS protocol config failed: {e}")))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| AirError::Config(format!("invalid TLS cert/key: {e}")))?;

    tls_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(Arc::new(tls_config))
}

/// Axum `Listener` wrapper performing non-blocking per-connection TLS handshakes.
pub struct TlsListener {
    local_addr: SocketAddr,
    rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
    accept_task: JoinHandle<()>,
}

impl TlsListener {
    pub fn new(listener: TcpListener, acceptor: TlsAcceptor) -> Result<Self> {
        let local_addr = listener.local_addr()?;
        let (tx, rx) = mpsc::channel(64);
        let accept_task = tokio::spawn(async move {
            loop {
                let (stream, addr) = tokio::select! {
                    _ = tx.closed() => break,
                    res = listener.accept() => match res {
                        Ok(conn) => conn,
                        Err(err) => {
                            tracing::warn!("TLS TCP accept error: {err}");
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    }
                };
                let acceptor = acceptor.clone();
                let tx = tx.clone();
                tokio::spawn(async move {
                    match acceptor.accept(stream).await {
                        Ok(tls_stream) => {
                            let _ = tx.send((tls_stream, addr)).await;
                        }
                        Err(err) => {
                            tracing::debug!("TLS handshake failed from {addr}: {err}");
                        }
                    }
                });
            }
        });

        Ok(Self {
            local_addr,
            rx,
            accept_task,
        })
    }
}

impl Drop for TlsListener {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(conn) => conn,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}

/// Starts the HTTP server on `0.0.0.0:<port>` with default configuration.
pub async fn start_server(port: u16) -> Result<()> {
    start_server_with_config(ServerConfig::new(port)).await
}

/// Starts the HTTP or HTTPS server using the supplied `ServerConfig`.
pub async fn start_server_with_config(config: ServerConfig) -> Result<()> {
    let addr = SocketAddr::from(([0, 0, 0, 0], config.port));
    let listener = TcpListener::bind(addr).await?;
    serve_with_listener(listener, config).await
}

/// Starts the HTTP or HTTPS server with graceful shutdown, ready notification, and optional request logs.
pub async fn start_server_with_shutdown(
    host: &str,
    config: ServerConfig,
    shutdown_rx: watch::Receiver<bool>,
    log_tx: Option<mpsc::Sender<RequestLogEvent>>,
    ready_tx: Option<oneshot::Sender<SocketAddr>>,
) -> Result<SocketAddr> {
    let ip: std::net::IpAddr = host
        .parse()
        .map_err(|e| AirError::Config(format!("invalid bind host '{host}': {e}")))?;
    let listener = TcpListener::bind(SocketAddr::from((ip, config.port))).await?;
    let bound = listener.local_addr()?;
    serve_with_listener_and_shutdown(listener, config, shutdown_rx, log_tx, ready_tx).await?;
    Ok(bound)
}

/// Serves `config` on an already-bound `TcpListener` (useful for tests on port `0`).
pub async fn serve_with_listener(listener: TcpListener, config: ServerConfig) -> Result<()> {
    let (_tx, rx) = watch::channel(false);
    serve_with_listener_and_shutdown(listener, config, rx, None, None).await
}

/// Serves `config` on `listener` until `shutdown_rx` turns `true`, optionally emitting request logs.
pub async fn serve_with_listener_and_shutdown(
    listener: TcpListener,
    config: ServerConfig,
    mut shutdown_rx: watch::Receiver<bool>,
    log_tx: Option<mpsc::Sender<RequestLogEvent>>,
    ready_tx: Option<oneshot::Sender<SocketAddr>>,
) -> Result<()> {
    let mut state = AppState::from_config(&config)?;
    if let Some(tx) = log_tx {
        state = state.with_log_sender(tx);
    }
    let app = create_router_with_state(state);
    let addr = listener.local_addr()?;
    let shutdown_fut = async move {
        while !*shutdown_rx.borrow() {
            if shutdown_rx.changed().await.is_err() {
                break;
            }
        }
    };

    match (&config.tls_cert, &config.tls_key) {
        (Some(cert), Some(key)) => {
            let tls_cfg = load_tls_config(cert, key)?;
            let tls_listener = TlsListener::new(listener, TlsAcceptor::from(tls_cfg))?;
            if let Some(tx) = ready_tx {
                let _ = tx.send(addr);
            }
            tracing::info!("Air.rs HTTPS server listening on https://{}", addr);
            axum::serve(tls_listener, app)
                .with_graceful_shutdown(shutdown_fut)
                .await
                .map_err(|e| AirError::Server(e.to_string()))
        }
        (None, None) => {
            if let Some(tx) = ready_tx {
                let _ = tx.send(addr);
            }
            tracing::info!("Air.rs HTTP server listening on http://{}", addr);
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_fut)
                .await
                .map_err(|e| AirError::Server(e.to_string()))
        }
        _ => Err(AirError::Config(
            "both tls_cert and tls_key must be provided to enable TLS".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use air_core::model::GGUF_MAGIC;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_app_state_from_gguf_extracts_tokenizer_and_arch() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count

        // 1. general.architecture = "llama"
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // String
        write_gguf_str(&mut buf, "llama");

        // 2. llama.block_count = 0 (avoid needing layer weights)
        write_gguf_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes()); // Uint32
        buf.extend_from_slice(&0u32.to_le_bytes());

        // 3. tokenizer.ggml.model = "gpt2"
        write_gguf_str(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes()); // String
        write_gguf_str(&mut buf, "gpt2");

        // 4. tokenizer.ggml.tokens = ["<unk>", "hello", "world"]
        write_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // Array
        buf.extend_from_slice(&8u32.to_le_bytes()); // element type: String
        buf.extend_from_slice(&3u64.to_le_bytes()); // len = 3
        for tok in ["<unk>", "hello", "world"] {
            write_gguf_str(&mut buf, tok);
        }

        // Tensor infos: token_embd.weight [8, 3] F32, output_norm.weight [8] F32
        let emb_bytes = 8 * 3 * 4;
        let norm_bytes = 8 * 4;

        write_gguf_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        write_gguf_str(&mut buf, "output_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&(emb_bytes as u64).to_le_bytes());

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for _ in 0..(emb_bytes + norm_bytes) / 4 {
            buf.extend_from_slice(&0.1f32.to_le_bytes());
        }

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("air_srv_gguf_{ts}.gguf"));
        std::fs::write(&path, &buf).unwrap();

        let mut cfg = ServerConfig::new(0);
        cfg.model_path = Some(path.clone());
        let state = AppState::from_config(&cfg).expect("load gguf state");
        let _ = std::fs::remove_file(&path);

        assert_eq!(state.chat_model_type, "llama");
        assert!(state.tokenizer.is_some());
        assert_eq!(state.tokenizer.as_ref().unwrap().vocab_size(), 3);
    }

    #[test]
    fn test_from_config_loads_uqe_manifest_directly() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("air_srv_uqe_{ts}"));
        std::fs::create_dir_all(&dir).unwrap();
        let bin_path = dir.join("tiny.bin");
        let uqe_path = dir.join("tiny.uqe.json");

        // 1 block of Q4_0 (32 weights): 4-byte f32 scale + 16-byte nibbles = 20 bytes
        let mut bin = Vec::new();
        bin.extend_from_slice(&0.1f32.to_le_bytes());
        bin.extend_from_slice(&[0x11u8; 16]);
        std::fs::write(&bin_path, &bin).unwrap();

        let manifest = serde_json::json!({
            "config": {
                "model_type": "llama",
                "vocab_size": 4,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 4
            },
            "weights_file": "tiny.bin",
            "tensors": [{
                "name": "model.embed_tokens.weight",
                "shape": [4, 8],
                "orig_len": 32,
                "padded_len": 32,
                "format": "Q4_0",
                "offset": 0,
                "bytes": 20
            }]
        });
        std::fs::write(&uqe_path, manifest.to_string()).unwrap();

        let mut cfg = ServerConfig::new(0);
        cfg.model_path = Some(uqe_path);
        let state = AppState::from_config(&cfg).expect("load .uqe.json state directly");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(state.chat_model_type, "llama");
    }
}
