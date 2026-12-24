use super::jinja::render_chat_template;
use crate::error::Result;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    ChatMl,
    Llama3,
    Llama4,
    Gemma,
    Gemma4,
    DeepSeek,
    Glm,
    Kimi,
    Harmony,
    Mistral,
    Auto,
}

impl ChatTemplateKind {
    /// Resolves template family from a HuggingFace `model_type` or GGUF architecture string.
    pub fn from_model_type(model_type: &str) -> Self {
        let lower = model_type.trim().to_ascii_lowercase();
        if lower.contains("gpt_oss") || lower.contains("gpt-oss") || lower.contains("harmony") {
            Self::Harmony
        } else if lower.contains("gemma4") || lower.contains("gemma-4") {
            Self::Gemma4
        } else if lower.contains("gemma") {
            Self::Gemma
        } else if lower.contains("mistral")
            || lower.contains("mixtral")
            || lower.contains("devstral")
            || lower.contains("magistral")
        {
            Self::Mistral
        } else if lower.contains("llama4") || lower.contains("llama-4") {
            Self::Llama4
        } else if lower.contains("llama") {
            Self::Llama3
        } else if lower.contains("glm") {
            Self::Glm
        } else if lower.contains("kimi") || lower.contains("moonshot") {
            Self::Kimi
        } else if lower.contains("deepseek") {
            Self::DeepSeek
        } else if lower.contains("qwen")
            || lower.contains("bonsai")
            || lower.contains("inkling")
            || lower.contains("lfm")
            || lower.contains("smollm")
            || lower.contains("yi")
            || lower.contains("phi")
            || lower.contains("olmo")
            || lower.contains("nemotron")
            || lower.contains("granite")
            || lower.contains("minimax")
            || lower.contains("ernie")
            || lower.contains("hunyuan")
            || lower.contains("seed_oss")
            || lower.contains("exaone")
            || lower.contains("cohere")
            || lower.contains("command_a")
            || lower.contains("falcon")
            || lower.contains("jamba")
            || lower.contains("zamba")
            || lower.contains("bamba")
            || lower.contains("mimo")
            || lower.contains("step3")
            || lower.contains("afmoe")
            || lower.contains("internlm")
            || lower.contains("baichuan")
            || lower.contains("solar")
            || lower.contains("aya")
        {
            Self::ChatMl
        } else {
            Self::Auto
        }
    }
}

pub struct ChatTemplateFormatter;

impl ChatTemplateFormatter {
    pub fn format(messages: &[ChatMessage], system_override: Option<&str>) -> Result<String> {
        let mut out = String::new();

        if let Some(sys) = system_override {
            let _ = writeln!(out, "<|im_start|>system\n{sys}<|im_end|>");
        }

        for msg in messages {
            let _ = writeln!(out, "<|im_start|>{}\n{}<|im_end|>", msg.role, msg.content);
        }

        out.push_str("<|im_start|>assistant\n");
        Ok(out)
    }

    pub fn format_for_model(
        model_type: &str,
        messages: &[ChatMessage],
        system_override: Option<&str>,
    ) -> Result<String> {
        Self::format_with_kind(
            ChatTemplateKind::from_model_type(model_type),
            messages,
            system_override,
        )
    }

    /// Renders a HuggingFace Jinja2 `chat_template` string directly.
    pub fn format_with_template(
        template: &str,
        messages: &[ChatMessage],
        system_override: Option<&str>,
        add_generation_prompt: bool,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String> {
        render_chat_template(
            template,
            messages,
            system_override,
            add_generation_prompt,
            bos_token,
            eos_token,
        )
    }

    /// Loads `tokenizer_config.json["chat_template"]` (string or `{name, template}` array).
    pub fn load_hf_chat_template(dir: &Path) -> Option<(String, String, String)> {
        let raw = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok()?;
        let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
        let tpl = match val.get("chat_template")? {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(arr) => arr
                .iter()
                .find(|e| e.get("name").and_then(|n| n.as_str()) == Some("default"))
                .or_else(|| arr.first())
                .and_then(|e| e.get("template"))
                .and_then(|t| t.as_str())?
                .to_string(),
            _ => return None,
        };
        let extract_tok = |key: &str| -> String {
            match val.get(key) {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(serde_json::Value::Object(m)) => m
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                _ => String::new(),
            }
        };
        Some((tpl, extract_tok("bos_token"), extract_tok("eos_token")))
    }

    /// Uses `tokenizer_config.json["chat_template"]` via Jinja2 when available, else built-in format.
    pub fn format_for_dir(
        dir: &Path,
        model_type: &str,
        messages: &[ChatMessage],
        system_override: Option<&str>,
    ) -> Result<String> {
        if let Some((tpl, bos, eos)) = Self::load_hf_chat_template(dir) {
            if let Ok(rendered) =
                Self::format_with_template(&tpl, messages, system_override, true, &bos, &eos)
            {
                return Ok(rendered);
            }
        }
        Self::format_for_model(model_type, messages, system_override)
    }

    pub fn format_with_kind(
        kind: ChatTemplateKind,
        messages: &[ChatMessage],
        system_override: Option<&str>,
    ) -> Result<String> {
        match kind {
            ChatTemplateKind::ChatMl | ChatTemplateKind::Auto => {
                Self::format(messages, system_override)
            }
            ChatTemplateKind::Llama3 => {
                let mut out = String::from("<|begin_of_text|>");
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = write!(
                        out,
                        "<|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|>"
                    );
                }
                for msg in messages {
                    let _ = write!(
                        out,
                        "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                        msg.role, msg.content
                    );
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                Ok(out)
            }
            ChatTemplateKind::Llama4 => {
                let mut out = String::from("<|begin_of_text|>");
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = write!(out, "<|header_start|>system<|header_end|>\n\n{sys}<|eot|>");
                }
                for msg in messages {
                    let _ = write!(
                        out,
                        "<|header_start|>{}<|header_end|>\n\n{}<|eot|>",
                        msg.role, msg.content
                    );
                }
                out.push_str("<|header_start|>assistant<|header_end|>\n\n");
                Ok(out)
            }
            ChatTemplateKind::Gemma => {
                let mut out = String::new();
                let mut pending_sys = system_override
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                for msg in messages {
                    if msg.role.eq_ignore_ascii_case("system") {
                        match &mut pending_sys {
                            Some(s) => {
                                s.push_str("\n\n");
                                s.push_str(&msg.content);
                            }
                            None => pending_sys = Some(msg.content.clone()),
                        }
                        continue;
                    }
                    let role = if msg.role.eq_ignore_ascii_case("assistant")
                        || msg.role.eq_ignore_ascii_case("model")
                    {
                        "model"
                    } else {
                        "user"
                    };
                    if role == "user" {
                        if let Some(sys) = pending_sys.take() {
                            let _ = writeln!(
                                out,
                                "<start_of_turn>user\n{sys}\n\n{}<end_of_turn>",
                                msg.content
                            );
                            continue;
                        }
                    }
                    let _ = writeln!(out, "<start_of_turn>{role}\n{}<end_of_turn>", msg.content);
                }
                if let Some(sys) = pending_sys {
                    let _ = writeln!(out, "<start_of_turn>user\n{sys}<end_of_turn>");
                }
                out.push_str("<start_of_turn>model\n");
                Ok(out)
            }
            ChatTemplateKind::Gemma4 => {
                let mut out = String::new();
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = writeln!(out, "<|turn>system\n{sys}<turn|>");
                }
                for msg in messages {
                    let role = if msg.role.eq_ignore_ascii_case("assistant") {
                        "model"
                    } else {
                        msg.role.as_str()
                    };
                    let _ = writeln!(out, "<|turn>{role}\n{}<turn|>", msg.content);
                }
                out.push_str("<|turn>model\n");
                Ok(out)
            }
            ChatTemplateKind::DeepSeek => {
                let mut out = String::from("<｜begin▁of▁sentence｜>");
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = write!(out, "{sys}\n\n");
                }
                for msg in messages {
                    if msg.role.eq_ignore_ascii_case("system") {
                        let _ = write!(out, "{}\n\n", msg.content);
                    } else if msg.role.eq_ignore_ascii_case("user") {
                        let _ = write!(out, "User: {}\n\n", msg.content);
                    } else if msg.role.eq_ignore_ascii_case("assistant") {
                        let _ = write!(out, "Assistant: {}<｜end▁of▁sentence｜>", msg.content);
                    } else {
                        let _ = write!(out, "{}: {}\n\n", msg.role, msg.content);
                    }
                }
                out.push_str("Assistant:");
                Ok(out)
            }
            ChatTemplateKind::Glm => {
                let mut out = String::from("[gMASK]<sop>");
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = write!(out, "<|system|>\n{sys}");
                }
                for msg in messages {
                    let _ = write!(out, "<|{}|>\n{}", msg.role, msg.content);
                }
                out.push_str("<|assistant|>\n");
                Ok(out)
            }
            ChatTemplateKind::Kimi => {
                let mut out = String::new();
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = write!(out, "<|im_system|>system<|im_middle|>{sys}<|im_end|>");
                }
                for msg in messages {
                    let _ = write!(
                        out,
                        "<|im_{}|>{}<|im_middle|>{}<|im_end|>",
                        msg.role, msg.role, msg.content
                    );
                }
                out.push_str("<|im_assistant|>assistant<|im_middle|>");
                Ok(out)
            }
            ChatTemplateKind::Harmony => {
                let mut out = String::new();
                if let Some(sys) = system_override.filter(|s| !s.is_empty()) {
                    let _ = write!(out, "<|start|>system<|message|>{sys}<|end|>");
                }
                for msg in messages {
                    let _ = write!(
                        out,
                        "<|start|>{}<|message|>{}<|end|>",
                        msg.role, msg.content
                    );
                }
                out.push_str("<|start|>assistant");
                Ok(out)
            }
            ChatTemplateKind::Mistral => {
                let mut out = String::from("<s>");
                let mut pending_sys = system_override
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                for msg in messages {
                    if msg.role.eq_ignore_ascii_case("system") {
                        match &mut pending_sys {
                            Some(s) => {
                                s.push_str("\n\n");
                                s.push_str(&msg.content);
                            }
                            None => pending_sys = Some(msg.content.clone()),
                        }
                    } else if msg.role.eq_ignore_ascii_case("assistant") {
                        let _ = write!(out, "{}</s>", msg.content);
                    } else if let Some(sys) = pending_sys.take() {
                        let _ = write!(out, "[INST] {sys}\n\n{} [/INST]", msg.content);
                    } else {
                        let _ = write!(out, "[INST] {} [/INST]", msg.content);
                    }
                }
                if let Some(sys) = pending_sys {
                    let _ = write!(out, "[INST] {sys} [/INST]");
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chat_template_formats_all_model_families() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hello".into(),
        }];

        let chatml =
            ChatTemplateFormatter::format_for_model("qwen3_5", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            chatml,
            "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
        // Backwards-compatible format() matches ChatML
        assert_eq!(
            chatml,
            ChatTemplateFormatter::format(&msgs, Some("Sys")).unwrap()
        );

        let llama = ChatTemplateFormatter::format_for_model("llama3", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            llama,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSys<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );

        let gemma = ChatTemplateFormatter::format_for_model("gemma3", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            gemma,
            "<start_of_turn>user\nSys\n\nHello<end_of_turn>\n<start_of_turn>model\n"
        );

        let ds =
            ChatTemplateFormatter::format_for_model("deepseek_v3", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            ds,
            "<｜begin▁of▁sentence｜>Sys\n\nUser: Hello\n\nAssistant:"
        );

        let harm = ChatTemplateFormatter::format_for_model("gpt_oss", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            harm,
            "<|start|>system<|message|>Sys<|end|><|start|>user<|message|>Hello<|end|><|start|>assistant"
        );

        let mistral =
            ChatTemplateFormatter::format_for_model("mistral3", &msgs, Some("Sys")).unwrap();
        assert_eq!(mistral, "<s>[INST] Sys\n\nHello [/INST]");

        let llama4 = ChatTemplateFormatter::format_for_model("llama4", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            llama4,
            "<|begin_of_text|><|header_start|>system<|header_end|>\n\nSys<|eot|><|header_start|>user<|header_end|>\n\nHello<|eot|><|header_start|>assistant<|header_end|>\n\n"
        );

        let gemma4 = ChatTemplateFormatter::format_for_model("gemma4", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            gemma4,
            "<|turn>system\nSys<turn|>\n<|turn>user\nHello<turn|>\n<|turn>model\n"
        );

        let glm = ChatTemplateFormatter::format_for_model("glm5", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            glm,
            "[gMASK]<sop><|system|>\nSys<|user|>\nHello<|assistant|>\n"
        );

        let kimi = ChatTemplateFormatter::format_for_model("kimi_k2", &msgs, Some("Sys")).unwrap();
        assert_eq!(
            kimi,
            "<|im_system|>system<|im_middle|>Sys<|im_end|><|im_user|>user<|im_middle|>Hello<|im_end|><|im_assistant|>assistant<|im_middle|>"
        );
    }

    #[test]
    fn test_jinja_chat_template_rendering() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: " Hi ".into(),
        }];
        let tpl = "{{ bos_token }}{%- set ns = namespace(seen=false) -%}{%- for m in messages -%}{% if m['role'] == 'system' %}{% set ns.seen = true %}[S]{{ m.content | trim }}[/S]{% elif m.role == 'user' %}[U]{{ m.content.strip() }}[/U]{% endif %}{%- endfor -%}{% if add_generation_prompt and ns.seen %}[A]{% endif %}{{ eos_token }}";
        let out = ChatTemplateFormatter::format_with_template(
            tpl,
            &msgs,
            Some("Sys"),
            true,
            "<BOS>",
            "<EOS>",
        )
        .unwrap();
        assert_eq!(out, "<BOS>[S]Sys[/S][U]Hi[/U][A]<EOS>");

        // Quote-aware tag close and bracket/colon subscripts
        let quoted_tpl =
            "{{ \"a}}b\" }}{% for m in messages %}{{ m['a:b'] }}{{ m['a]b'] }}{% endfor %}";
        let qout =
            ChatTemplateFormatter::format_with_template(quoted_tpl, &msgs, None, false, "", "")
                .unwrap();
        assert_eq!(qout, "a}}b");
    }
}
