use serde_json::Value;

/// Pure-Rust regex-equivalent pre-tokenization modes matching major LLM families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    Whitespace,
    LeadingSpace,
    Gpt2,
    Cl100kBase,
    Llama3,
    Qwen2,
}

#[inline]
fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

#[inline]
fn match_contraction(s: &str, case_insensitive: bool) -> usize {
    if !s.starts_with('\'') {
        return 0;
    }
    let tail = &s[1..];
    let mut chars = tail.chars();
    let Some(c1) = chars.next() else {
        return 0;
    };
    let c2 = chars.next();
    let c1l = if case_insensitive {
        c1.to_ascii_lowercase()
    } else {
        c1
    };
    let c2l = c2.map(|c| {
        if case_insensitive {
            c.to_ascii_lowercase()
        } else {
            c
        }
    });
    if let Some(c2l) = c2l {
        if matches!([c1l, c2l], ['r', 'e'] | ['v', 'e'] | ['l', 'l']) {
            return 1 + c1.len_utf8() + c2.unwrap().len_utf8();
        }
    }
    if matches!(c1l, 's' | 't' | 'm' | 'd') {
        return 1 + c1.len_utf8();
    }
    0
}

fn split_leading_space(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            if i > start && !bytes[start].is_ascii_whitespace() {
                chunks.push(&text[start..i]);
                start = i;
            }
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() {
                if i - start > 1 {
                    chunks.push(&text[start..(i - 1)]);
                    start = i - 1;
                }
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                chunks.push(&text[start..i]);
                start = i;
            } else {
                chunks.push(&text[start..i]);
                start = i;
            }
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

/// Splits ordinary text into regex-equivalent pre-token spans without external crates.
pub fn pre_tokenize(kind: PreTokenizerKind, text: &str) -> Vec<&str> {
    match kind {
        PreTokenizerKind::Whitespace => text.split_whitespace().collect(),
        PreTokenizerKind::LeadingSpace => split_leading_space(text),
        PreTokenizerKind::Gpt2 => pre_tokenize_gpt2(text),
        PreTokenizerKind::Cl100kBase => pre_tokenize_tiktoken(text, 3, false),
        PreTokenizerKind::Llama3 => pre_tokenize_tiktoken(text, 3, true),
        PreTokenizerKind::Qwen2 => pre_tokenize_tiktoken(text, 1, false),
    }
}

fn pre_tokenize_gpt2(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let clen = match_contraction(rest, false);
        if clen > 0 {
            out.push(&text[pos..pos + clen]);
            pos += clen;
            continue;
        }
        let mut it = rest.char_indices().peekable();
        let Some((_, first)) = it.peek().copied() else {
            break;
        };
        let mut lead = 0usize;
        let next_ch = if first == ' ' {
            it.next();
            if let Some((_, ch2)) = it.peek().copied() {
                if !ch2.is_whitespace() {
                    lead = 1;
                    ch2
                } else {
                    first
                }
            } else {
                first
            }
        } else {
            first
        };
        if next_ch.is_alphabetic() {
            let mut end = pos + lead;
            for (_, c) in it {
                if c.is_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..end]);
            pos = end;
        } else if next_ch.is_numeric() {
            let mut end = pos + lead;
            for (_, c) in it {
                if c.is_numeric() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..end]);
            pos = end;
        } else if !next_ch.is_whitespace() {
            let mut end = pos + lead;
            for (_, c) in it {
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..end]);
            pos = end;
        } else {
            // Trailing whitespace run, reserving last space before next non-ws char.
            let mut end = pos;
            let mut last_char_start = pos;
            let mut hit_non_ws = false;
            for (idx, c) in rest.char_indices() {
                if c.is_whitespace() {
                    last_char_start = pos + idx;
                    end = pos + idx + c.len_utf8();
                } else {
                    hit_non_ws = true;
                    break;
                }
            }
            if hit_non_ws && last_char_start > pos {
                out.push(&text[pos..last_char_start]);
                pos = last_char_start;
            } else {
                out.push(&text[pos..end]);
                pos = end;
            }
        }
    }
    out
}

fn pre_tokenize_tiktoken(text: &str, max_digits: usize, slash_in_punct: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let clen = match_contraction(rest, true);
        if clen > 0 {
            out.push(&text[pos..pos + clen]);
            pos += clen;
            continue;
        }
        let mut chars = rest.char_indices().peekable();
        let Some((_, c0)) = chars.peek().copied() else {
            break;
        };

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if c0.is_alphabetic() {
            let mut end = pos;
            for (_, c) in chars {
                if c.is_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..end]);
            pos = end;
            continue;
        }
        if !is_newline(c0) && !c0.is_numeric() {
            let mut look = chars.clone();
            look.next();
            if let Some((_, c1)) = look.peek().copied() {
                if c1.is_alphabetic() {
                    let mut end = pos + c0.len_utf8();
                    for (_, c) in look {
                        if c.is_alphabetic() {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[pos..end]);
                    pos = end;
                    continue;
                }
            }
        }

        // \p{N}{1,max_digits}
        if c0.is_numeric() {
            let mut end = pos;
            let mut count = 0usize;
            for (_, c) in chars {
                if c.is_numeric() && count < max_digits {
                    end += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            out.push(&text[pos..end]);
            pos = end;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]* (Llama3 also keeps '/' in trailing set)
        let lead_space = if c0 == ' ' { 1 } else { 0 };
        let mut p_it = chars.clone();
        if lead_space == 1 {
            p_it.next();
        }
        if let Some((_, p0)) = p_it.peek().copied() {
            if !p0.is_whitespace() && !p0.is_alphabetic() && !p0.is_numeric() {
                let mut end = pos + lead_space;
                while let Some((_, c)) = p_it.peek().copied() {
                    if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                        end += c.len_utf8();
                        p_it.next();
                    } else {
                        break;
                    }
                }
                while let Some((_, c)) = p_it.peek().copied() {
                    if is_newline(c) || (slash_in_punct && c == '/') {
                        end += c.len_utf8();
                        p_it.next();
                    } else {
                        break;
                    }
                }
                out.push(&text[pos..end]);
                pos = end;
                continue;
            }
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut end = pos;
        let mut saw_nl = false;
        let mut last_nl_end = pos;
        let mut last_ws_start = pos;
        let mut hit_non_ws = false;
        for (idx, c) in rest.char_indices() {
            if c.is_whitespace() {
                last_ws_start = pos + idx;
                end = pos + idx + c.len_utf8();
                if is_newline(c) {
                    saw_nl = true;
                    last_nl_end = end;
                }
            } else {
                hit_non_ws = true;
                break;
            }
        }
        if saw_nl {
            out.push(&text[pos..last_nl_end]);
            pos = last_nl_end;
        } else if hit_non_ws && last_ws_start > pos {
            out.push(&text[pos..last_ws_start]);
            pos = last_ws_start;
        } else {
            out.push(&text[pos..end]);
            pos = end;
        }
    }
    out
}

/// Detects the matching pre-tokenizer from a HuggingFace `tokenizer.json` document.
pub fn detect_hf_pre_tokenizer(tokenizer_json: &Value) -> Option<PreTokenizerKind> {
    fn visit(node: &Value) -> Option<PreTokenizerKind> {
        let ty = node.get("type").and_then(Value::as_str)?;
        match ty {
            "Sequence" => {
                let arr = node.get("pretokenizers")?.as_array()?;
                arr.iter().find_map(visit)
            }
            "Split" => {
                let pat = node
                    .get("pattern")
                    .and_then(|p| p.get("Regex"))
                    .and_then(Value::as_str)?;
                if pat.contains("[\\r\\n/]*") || pat.contains("[/\\r\\n]*") {
                    Some(PreTokenizerKind::Llama3)
                } else if pat.contains("\\p{N}") && !pat.contains("\\p{N}{1,3}") {
                    Some(PreTokenizerKind::Qwen2)
                } else if pat.contains("(?i:") && pat.contains("\\p{N}{1,3}") {
                    Some(PreTokenizerKind::Cl100kBase)
                } else if pat.contains("'s|'t|'re") {
                    Some(PreTokenizerKind::Gpt2)
                } else {
                    None
                }
            }
            "ByteLevel" => Some(PreTokenizerKind::Gpt2),
            "Whitespace" | "WhitespaceSplit" => Some(PreTokenizerKind::Whitespace),
            _ => None,
        }
    }
    visit(tokenizer_json.get("pre_tokenizer")?)
}

/// Maps GGUF `tokenizer.ggml.pre` metadata strings to `PreTokenizerKind`.
pub fn from_gguf_pre(pre: &str) -> Option<PreTokenizerKind> {
    match pre.to_ascii_lowercase().as_str() {
        "gpt-2" | "gpt2" | "mpt" => Some(PreTokenizerKind::Gpt2),
        "llama3" | "llama-b3" | "llama-bpe" | "tekken" => Some(PreTokenizerKind::Llama3),
        "qwen2" | "qwen3" => Some(PreTokenizerKind::Qwen2),
        "cl100k" | "deepseek-v3" | "deepseek-llm" | "deepseek3" => {
            Some(PreTokenizerKind::Cl100kBase)
        }
        _ => None,
    }
}
