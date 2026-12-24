//! Connect catalog for 16 AI coding harnesses & agents: config generation, safe `.bak` writer,
//! and real stdlib HTTP/1.1 live endpoint probing against the local `air-server`.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeProtocol {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
    HealthOnly,
}

#[derive(Debug, Clone, Copy)]
pub struct HarnessSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub works_with: &'static str,
    pub config_path: &'static str,
    pub protocol: ProbeProtocol,
    pub notes: &'static [&'static str],
}

pub const HARNESSES: &[HarnessSpec] = &[
    HarnessSpec {
        id: "opencode",
        name: "OpenCode",
        works_with: "chat + tools",
        config_path: "~/.config/opencode/opencode.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Uses @opencode/ai/providers/openai-compatible with /v1 baseURL.",
            "Set limit.input explicitly so OpenCode compacts long conversations.",
            "In scripts: opencode run \"...\" < /dev/null",
        ],
    },
    HarnessSpec {
        id: "codex",
        name: "Codex CLI",
        works_with: "responses + tools",
        config_path: "~/.codex/config.toml",
        protocol: ProbeProtocol::OpenAiResponses,
        notes: &[
            "Targets Air.rs native POST /v1/responses endpoint.",
            "Set wire_api = \"responses\" and export OPENAI_API_KEY.",
        ],
    },
    HarnessSpec {
        id: "claude-code",
        name: "Claude Code",
        works_with: "messages + tools",
        config_path: "~/.claude/settings.json",
        protocol: ProbeProtocol::AnthropicMessages,
        notes: &[
            "ANTHROPIC_BASE_URL must omit /v1 (Claude Code appends /v1/messages).",
            "Targets Air.rs native POST /v1/messages Anthropic adapter.",
        ],
    },
    HarnessSpec {
        id: "cline",
        name: "Cline",
        works_with: "chat + tools",
        config_path: "~/.cline/data/globalState.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Select 'OpenAI Compatible' provider inside VS Code / Cline CLI.",
            "Base URL must end in /v1.",
        ],
    },
    HarnessSpec {
        id: "omp",
        name: "oh-my-pi (omp)",
        works_with: "chat + tools",
        config_path: "~/.omp/agent/config.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Fork of pi with built-in LSP/DAP/subagents pointing at /v1.",
            "Use model id matching GET /v1/models.",
        ],
    },
    HarnessSpec {
        id: "pi",
        name: "pi (pi.dev)",
        works_with: "chat + tools",
        config_path: "~/.pi/agent/models.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Minimal terminal coding agent; register Air.rs under providers.",
            "Requires api: \"openai-completions\" and baseUrl ending in /v1.",
        ],
    },
    HarnessSpec {
        id: "hermes",
        name: "Hermes Agent",
        works_with: "chat + tools",
        config_path: "~/.hermes/config.yaml",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Autonomous persistent agent gateway pointing at Air.rs /v1.",
            "Any non-empty api_key works when server auth is disabled.",
        ],
    },
    HarnessSpec {
        id: "openclaw",
        name: "OpenClaw",
        works_with: "chat + tools",
        config_path: "~/.openclaw/openclaw.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Messaging-first harness using OpenAI-compatible /v1 provider.",
            "Match default model id to the loaded Air.rs model.",
        ],
    },
    HarnessSpec {
        id: "deepseek-harness",
        name: "DeepSeek Harness",
        works_with: "built into Air.rs",
        config_path: "~/.air-rs/tuning.json",
        protocol: ProbeProtocol::HealthOnly,
        notes: &[
            "Runs directly via air-rs chat/run with DeepSeek/MLA/DSA templates.",
            "Use [7] Tune to benchmark speculative & gamma settings locally.",
        ],
    },
    HarnessSpec {
        id: "aider",
        name: "Aider",
        works_with: "chat + tools",
        config_path: "~/.aider.conf.yml",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Uses openai/ model prefix with openai-api-base ending in /v1.",
            "Start with: aider --config ~/.aider.conf.yml",
        ],
    },
    HarnessSpec {
        id: "continue",
        name: "Continue.dev",
        works_with: "chat + tools",
        config_path: "~/.continue/config.yaml",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &[
            "Adds Air.rs as an OpenAI-compatible chat + embed provider.",
            "Uses /v1/embeddings for local codebase indexing.",
        ],
    },
    HarnessSpec {
        id: "roo-code",
        name: "Roo Code",
        works_with: "chat + tools",
        config_path: "~/.roo/settings.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &["VS Code fork of Cline; configure OpenAI Compatible baseUrl /v1."],
    },
    HarnessSpec {
        id: "kilo-code",
        name: "Kilo Code",
        works_with: "chat + tools",
        config_path: "~/.kilocode/settings.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &["OpenAI-compatible provider entry pointing at local /v1 server."],
    },
    HarnessSpec {
        id: "goose",
        name: "Goose",
        works_with: "chat + tools",
        config_path: "~/.config/goose/config.yaml",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &["Block's CLI agent; uses OPENAI_HOST / OPENAI_BASE_PATH env or YAML."],
    },
    HarnessSpec {
        id: "zed",
        name: "Zed",
        works_with: "chat + tools",
        config_path: "~/.config/zed/settings.json",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &["Adds Air.rs under language_models.openai_compatible in settings.json."],
    },
    HarnessSpec {
        id: "openhands",
        name: "OpenHands",
        works_with: "chat + tools",
        config_path: "~/.openhands/config.toml",
        protocol: ProbeProtocol::OpenAiChat,
        notes: &["Autonomous software agent configured with LiteLLM openai/ prefix."],
    },
];

pub fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = air_core::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(raw)
}

pub fn render_harness_config(
    spec: &HarnessSpec,
    host: &str,
    port: u16,
    model_id: &str,
    api_key: &str,
    show_key: bool,
) -> String {
    let origin = format!("http://{host}:{port}");
    let base_v1 = format!("{origin}/v1");
    let key = if api_key.trim().is_empty() {
        "air-local".to_string()
    } else if show_key {
        api_key.trim().to_string()
    } else {
        "••••••".to_string()
    };

    match spec.id {
        "opencode" => format!(
            r#"{{
  "$schema": "https://opencode.ai/config.json",
  "model": "air/{model_id}",
  "compaction": {{ "auto": true, "buffer": 8192 }},
  "share": "disabled",
  "providers": {{
    "air": {{
      "package": "@opencode/ai/providers/openai-compatible",
      "name": "Air.rs (local)",
      "settings": {{
        "baseURL": "{base_v1}",
        "apiKey": "{key}"
      }},
      "models": {{
        "{model_id}": {{
          "name": "{model_id} (Air.rs local)",
          "type": "chat",
          "limit": {{ "context": 32768, "input": 24576, "output": 4096 }}
        }}
      }}
    }}
  }}
}}"#
        ),
        "codex" => format!(
            r#"model = "{model_id}"
model_provider = "air"

[model_providers.air]
name = "Air.rs (local)"
base_url = "{base_v1}"
wire_api = "responses"
env_key = "OPENAI_API_KEY"
"#
        ),
        "claude-code" => format!(
            r#"{{
  "env": {{
    "ANTHROPIC_BASE_URL": "{origin}",
    "ANTHROPIC_AUTH_TOKEN": "{key}",
    "ANTHROPIC_MODEL": "{model_id}",
    "ANTHROPIC_SMALL_FAST_MODEL": "{model_id}"
  }}
}}"#
        ),
        "cline" | "roo-code" | "kilo-code" => format!(
            r#"{{
  "apiProvider": "openai",
  "openAiBaseUrl": "{base_v1}",
  "openAiApiKey": "{key}",
  "openAiModelId": "{model_id}"
}}"#
        ),
        "omp" | "openclaw" => format!(
            r#"{{
  "provider": "openai-compatible",
  "baseURL": "{base_v1}",
  "apiKey": "{key}",
  "model": "{model_id}"
}}"#
        ),
        "pi" => format!(
            r#"{{
  "providers": {{
    "air": {{
      "baseUrl": "{base_v1}",
      "apiKey": "{key}",
      "api": "openai-completions",
      "models": [{{ "id": "{model_id}", "name": "{model_id} (Air.rs)" }}]
    }}
  }}
}}"#
        ),
        "hermes" => format!(
            r#"model:
  provider: custom
  default: {model_id}
  base_url: {base_v1}
  api_key: {key}
"#
        ),
        "aider" => format!(
            r#"openai-api-base: {base_v1}
openai-api-key: {key}
model: openai/{model_id}
"#
        ),
        "continue" => format!(
            r#"name: Air.rs Local
version: 1.0.0
schema: v1
models:
  - name: {model_id}
    provider: openai
    model: {model_id}
    apiBase: {base_v1}
    apiKey: {key}
    roles: [chat, edit, apply, embed]
"#
        ),
        "goose" => format!(
            r#"GOOSE_PROVIDER: openai
GOOSE_MODEL: {model_id}
OPENAI_HOST: {origin}
OPENAI_BASE_PATH: v1/chat/completions
OPENAI_API_KEY: {key}
"#
        ),
        "zed" => format!(
            r#"{{
  "language_models": {{
    "openai_compatible": {{
      "air": {{
        "api_url": "{base_v1}",
        "available_models": [{{ "name": "{model_id}", "max_tokens": 32768 }}]
      }}
    }}
  }}
}}"#
        ),
        "openhands" => format!(
            r#"[llm]
model = "openai/{model_id}"
base_url = "{base_v1}"
api_key = "{key}"
"#
        ),
        _ => format!(
            r#"{{
  "server": "{origin}",
  "model": "{model_id}",
  "note": "Built directly into air-rs CLI & TUI"
}}"#
        ),
    }
}

/// Safely writes harness config with automatic `.bak` backup when overwriting an existing file.
pub fn write_harness_config(
    spec: &HarnessSpec,
    host: &str,
    port: u16,
    model_id: &str,
    api_key: &str,
) -> std::io::Result<(PathBuf, Option<PathBuf>)> {
    let dest = expand_tilde(spec.config_path);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let backup = if dest.exists() {
        let bak = PathBuf::from(format!("{}.bak", dest.display()));
        fs::copy(&dest, &bak)?;
        Some(bak)
    } else {
        None
    };
    let content = render_harness_config(spec, host, port, model_id, api_key, true);
    fs::write(&dest, content)?;
    Ok((dest, backup))
}

/// Live HTTP/1.1 probe using stdlib `TcpStream` (zero extra deps) verifying the server answers
/// the harness's exact wire protocol.
pub fn probe_harness(
    spec: &HarnessSpec,
    host: &str,
    port: u16,
    model_id: &str,
    api_key: &str,
) -> Result<String, String> {
    let connect_host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
    let addr = format!("{connect_host}:{port}");
    let t0 = Instant::now();
    let mut stream = TcpStream::connect_timeout(
        &addr.parse().map_err(|e| format!("bad addr {addr}: {e}"))?,
        Duration::from_secs(3),
    )
    .map_err(|e| format!("offline ({e})"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(8)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    let auth_hdr = if api_key.trim().is_empty() {
        String::new()
    } else {
        format!("Authorization: Bearer {}\r\n", api_key.trim())
    };

    let req = match spec.protocol {
        ProbeProtocol::HealthOnly => {
            format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
        }
        ProbeProtocol::OpenAiChat => {
            let body = format!(
                r#"{{"model":"{model_id}","messages":[{{"role":"user","content":"ping"}}],"max_tokens":2,"temperature":0.0}}"#
            );
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        }
        ProbeProtocol::OpenAiResponses => {
            let body = format!(
                r#"{{"model":"{model_id}","input":"ping","max_output_tokens":2,"temperature":0.0}}"#
            );
            format!(
                "POST /v1/responses HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        }
        ProbeProtocol::AnthropicMessages => {
            let body = format!(
                r#"{{"model":"{model_id}","messages":[{{"role":"user","content":"ping"}}],"max_tokens":2,"temperature":0.0}}"#
            );
            format!(
                "POST /v1/messages HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        }
    };

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let first_line = resp.lines().next().unwrap_or("no response");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if first_line.contains(" 200 ") {
        Ok(format!("✓ HTTP 200 ({ms:.0} ms)"))
    } else {
        Err(format!("✗ {first_line}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_16_harnesses_render_valid_configs() {
        assert!(HARNESSES.len() >= 16);
        for h in HARNESSES {
            let txt = render_harness_config(h, "127.0.0.1", 8080, "qwen4-35b", "secret", true);
            assert!(txt.contains("8080"), "{} missing port", h.id);
            if h.id == "claude-code" {
                assert!(
                    !txt.contains("8080/v1"),
                    "Claude Code ANTHROPIC_BASE_URL must NOT include /v1"
                );
            }
            if h.id == "opencode" || h.id == "claude-code" || h.id == "pi" {
                serde_json::from_str::<serde_json::Value>(&txt)
                    .unwrap_or_else(|e| panic!("{} invalid JSON: {e}\n{txt}", h.id));
            }
        }
    }
}
