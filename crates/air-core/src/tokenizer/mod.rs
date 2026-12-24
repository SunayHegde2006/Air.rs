pub mod bpe;
pub mod pre_tokenizer;
pub mod sentencepiece;
pub mod tiktoken;

pub use bpe::*;
pub use pre_tokenizer::*;
pub use sentencepiece::*;
pub use tiktoken::*;

use crate::error::Result;
use crate::types::TokenId;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>>;
    fn decode(&self, tokens: &[TokenId]) -> Result<String>;
    fn vocab_size(&self) -> usize;
    fn bos_token_id(&self) -> Option<TokenId>;
    fn eos_token_id(&self) -> Option<TokenId>;
}

/// WordPiece tokenizer (BERT / BGE / E5) using greedy longest-match-first with `##` subwords.
pub struct WordPieceTokenizer {
    vocab: HashMap<String, TokenId>,
    decoder: HashMap<TokenId, String>,
    unk_token: String,
    continuing_prefix: String,
    max_input_chars_per_word: usize,
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
}

impl WordPieceTokenizer {
    pub fn new(
        vocab: HashMap<String, TokenId>,
        unk_token: String,
        continuing_prefix: String,
        max_input_chars_per_word: usize,
        bos_id: Option<TokenId>,
        eos_id: Option<TokenId>,
    ) -> Self {
        let decoder = vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        Self {
            vocab,
            decoder,
            unk_token,
            continuing_prefix,
            max_input_chars_per_word: max_input_chars_per_word.max(1),
            bos_id,
            eos_id,
        }
    }

    fn tokenize_word(&self, word: &str, out: &mut Vec<TokenId>) {
        let unk_id = self.vocab.get(&self.unk_token).copied();
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > self.max_input_chars_per_word {
            if let Some(id) = unk_id {
                out.push(id);
            }
            return;
        }
        let mut start = 0;
        let mut word_ids = Vec::new();
        while start < chars.len() {
            let mut matched = None;
            for end in ((start + 1)..=chars.len()).rev() {
                let sub: String = chars[start..end].iter().collect();
                let piece = if start == 0 {
                    sub
                } else {
                    format!("{}{}", self.continuing_prefix, sub)
                };
                if let Some(&id) = self.vocab.get(&piece) {
                    matched = Some((end, id));
                    break;
                }
            }
            if let Some((end, id)) = matched {
                word_ids.push(id);
                start = end;
            } else {
                if let Some(id) = unk_id {
                    out.push(id);
                }
                return;
            }
        }
        out.extend(word_ids);
    }
}

impl Tokenizer for WordPieceTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let mut tokens = Vec::new();
        if add_special_tokens {
            if let Some(bos) = self.bos_id {
                tokens.push(bos);
            }
        }

        // Split whitespace and ASCII punctuation like standard BERT basic tokenization.
        let mut cur = String::new();
        let flush_word = |w: &mut String, out: &mut Vec<TokenId>| {
            if w.is_empty() {
                return;
            }
            let lower = w.to_lowercase();
            if self.vocab.contains_key(w.as_str()) || lower == *w {
                self.tokenize_word(w, out);
            } else {
                // Try exact first; if it resolves to [UNK], fall back to lowercased form.
                let before = out.len();
                self.tokenize_word(w, out);
                let unk_id = self.vocab.get(&self.unk_token).copied();
                if unk_id.is_some() && out.len() == before + 1 && out[before] == unk_id.unwrap() {
                    out.truncate(before);
                    self.tokenize_word(&lower, out);
                }
            }
            w.clear();
        };

        for ch in text.chars() {
            if ch.is_whitespace() {
                flush_word(&mut cur, &mut tokens);
            } else if ch.is_ascii_punctuation() {
                flush_word(&mut cur, &mut tokens);
                let mut p = ch.to_string();
                flush_word(&mut p, &mut tokens);
            } else {
                cur.push(ch);
            }
        }
        flush_word(&mut cur, &mut tokens);

        if add_special_tokens {
            if let Some(eos) = self.eos_id {
                tokens.push(eos);
            }
        }
        Ok(tokens)
    }

    fn decode(&self, tokens: &[TokenId]) -> Result<String> {
        let mut out = String::new();
        for &tok in tokens {
            if Some(tok) == self.bos_id || Some(tok) == self.eos_id {
                continue;
            }
            let Some(piece) = self.decoder.get(&tok) else {
                continue;
            };
            if let Some(cont) = piece.strip_prefix(&self.continuing_prefix) {
                out.push_str(cont);
            } else {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(piece);
            }
        }
        Ok(out)
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn bos_token_id(&self) -> Option<TokenId> {
        self.bos_id
    }

    fn eos_token_id(&self) -> Option<TokenId> {
        self.eos_id
    }
}

fn parse_token_id_value(val: &Value) -> Option<TokenId> {
    if let Some(id) = val.as_u64() {
        Some(id as TokenId)
    } else if let Some(arr) = val.as_array() {
        arr.first().and_then(|v| v.as_u64()).map(|id| id as TokenId)
    } else {
        None
    }
}

fn parse_token_str_value(val: &Value) -> Option<String> {
    if let Some(s) = val.as_str() {
        Some(s.to_string())
    } else {
        val.get("content")
            .and_then(|v| v.as_str())
            .map(str::to_string)
    }
}

struct HfSpecialConfig {
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    bos_str: Option<String>,
    eos_str: Option<String>,
    added_decoder_specials: HashMap<String, TokenId>,
    added_decoder_regular: HashMap<String, TokenId>,
}

fn read_hf_special_config(dir: &Path) -> HfSpecialConfig {
    let mut cfg = HfSpecialConfig {
        bos_id: None,
        eos_id: None,
        bos_str: None,
        eos_str: None,
        added_decoder_specials: HashMap::new(),
        added_decoder_regular: HashMap::new(),
    };

    if let Ok(raw) = fs::read_to_string(dir.join("config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            let text_cfg = val.get("text_config").filter(|v| v.is_object());
            cfg.bos_id = text_cfg
                .and_then(|t| t.get("bos_token_id"))
                .and_then(parse_token_id_value)
                .or_else(|| val.get("bos_token_id").and_then(parse_token_id_value));
            cfg.eos_id = text_cfg
                .and_then(|t| t.get("eos_token_id"))
                .and_then(parse_token_id_value)
                .or_else(|| val.get("eos_token_id").and_then(parse_token_id_value));
        }
    }

    if let Ok(raw) = fs::read_to_string(dir.join("tokenizer_config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            if cfg.bos_id.is_none() {
                cfg.bos_id = val.get("bos_token_id").and_then(parse_token_id_value);
            }
            if cfg.eos_id.is_none() {
                cfg.eos_id = val.get("eos_token_id").and_then(parse_token_id_value);
            }
            cfg.bos_str = val.get("bos_token").and_then(parse_token_str_value);
            cfg.eos_str = val.get("eos_token").and_then(parse_token_str_value);

            if let Some(decoder) = val.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                for (id_str, entry) in decoder {
                    if let (Ok(id), Some(content)) = (
                        id_str.parse::<TokenId>(),
                        entry.get("content").and_then(|c| c.as_str()),
                    ) {
                        // Treat omitted `special` as true for compatibility, honor explicit `false`.
                        let is_special = entry
                            .get("special")
                            .and_then(|s| s.as_bool())
                            .unwrap_or(true);
                        if is_special {
                            cfg.added_decoder_specials.insert(content.to_string(), id);
                        } else {
                            cfg.added_decoder_regular.insert(content.to_string(), id);
                        }
                    }
                }
            }
        }
    }

    cfg
}

fn decode_base64_bytes(input: &str) -> Option<Vec<u8>> {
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
    if cleaned.is_empty() || !cleaned.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return None;
        }
    }
    Some(out)
}

fn load_tiktoken_model(dir: &Path, sp: &HfSpecialConfig) -> Option<Box<dyn Tokenizer>> {
    let raw = fs::read_to_string(dir.join("tiktoken.model")).ok()?;
    let mut encoder = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (b64, rank_str) = trimmed.split_once(char::is_whitespace)?;
        let bytes = decode_base64_bytes(b64)?;
        let rank = rank_str.trim().parse::<TokenId>().ok()?;
        encoder.insert(bytes, rank);
    }
    if encoder.is_empty() {
        return None;
    }
    let specials = sp.added_decoder_specials.clone();
    let bos_id = sp
        .bos_id
        .or_else(|| sp.bos_str.as_deref().and_then(|s| specials.get(s).copied()));
    let eos_id = sp
        .eos_id
        .or_else(|| sp.eos_str.as_deref().and_then(|s| specials.get(s).copied()));
    let pre = if encoder.len() >= 128_000
        || sp.bos_str.as_deref() == Some("<|begin_of_text|>")
    {
        PreTokenizerKind::Llama3
    } else {
        PreTokenizerKind::Cl100kBase
    };
    Some(Box::new(
        TiktokenTokenizer::new(encoder, specials, bos_id, eos_id).with_pre_tokenizer(pre),
    ))
}

fn load_vocab_json_merges(dir: &Path, sp: &HfSpecialConfig) -> Option<Box<dyn Tokenizer>> {
    let raw = fs::read_to_string(dir.join("vocab.json")).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let obj = val.as_object()?;
    let mut vocab = HashMap::with_capacity(obj.len() + sp.added_decoder_specials.len());
    for (k, v) in obj {
        if let Some(id) = v.as_u64() {
            vocab.insert(k.clone(), id as TokenId);
        }
    }
    let mut specials = HashMap::new();
    for (k, id) in &sp.added_decoder_specials {
        vocab.entry(k.clone()).or_insert(*id);
        specials.insert(k.clone(), *id);
    }
    for (k, id) in &sp.added_decoder_regular {
        vocab.entry(k.clone()).or_insert(*id);
    }
    let mut merges = HashMap::new();
    if let Ok(mraw) = fs::read_to_string(dir.join("merges.txt")) {
        let mut rank = 0usize;
        for line in mraw.lines() {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() || line.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }
    }
    let bos_id = sp
        .bos_id
        .or_else(|| sp.bos_str.as_deref().and_then(|s| vocab.get(s).copied()));
    let eos_id = sp
        .eos_id
        .or_else(|| sp.eos_str.as_deref().and_then(|s| vocab.get(s).copied()));
    Some(Box::new(
        BpeTokenizer::with_special_tokens(vocab, merges, specials, bos_id, eos_id)
            .with_pre_tokenizer(PreTokenizerKind::Gpt2),
    ))
}

fn read_proto_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut out = 0u64;
    let mut shift = 0u32;
    while *pos < bytes.len() && shift < 64 {
        let b = bytes[*pos];
        *pos += 1;
        if shift == 63 && b > 1 {
            return None;
        }
        out |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return Some(out);
        }
        shift += 7;
    }
    None
}

fn load_sentencepiece_model(dir: &Path, sp: &HfSpecialConfig) -> Option<Box<dyn Tokenizer>> {
    let data = fs::read(dir.join("tokenizer.model")).ok()?;
    let mut pos = 0usize;
    let mut vocab = HashMap::new();
    let mut scores = HashMap::new();
    let mut tid: TokenId = 0;
    while pos < data.len() {
        let tag = read_proto_varint(&data, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 0x7;
        if field == 1 && wire == 2 {
            let len = read_proto_varint(&data, &mut pos)? as usize;
            let end = pos.checked_add(len)?;
            let sub = data.get(pos..end)?;
            pos = end;
            let mut sp_pos = 0usize;
            let mut piece: Option<String> = None;
            let mut score = 0.0f32;
            while sp_pos < sub.len() {
                let stag = read_proto_varint(sub, &mut sp_pos)?;
                let sf = stag >> 3;
                let sw = stag & 0x7;
                match (sf, sw) {
                    (1, 2) => {
                        let slen = read_proto_varint(sub, &mut sp_pos)? as usize;
                        let send = sp_pos.checked_add(slen)?;
                        let sbytes = sub.get(sp_pos..send)?;
                        sp_pos = send;
                        piece = Some(String::from_utf8_lossy(sbytes).into_owned());
                    }
                    (2, 5) => {
                        let send = sp_pos.checked_add(4)?;
                        let fb: [u8; 4] = sub.get(sp_pos..send)?.try_into().ok()?;
                        score = f32::from_le_bytes(fb);
                        sp_pos = send;
                    }
                    (_, 0) => {
                        read_proto_varint(sub, &mut sp_pos)?;
                    }
                    (_, 1) => {
                        sp_pos = sp_pos.checked_add(8)?;
                    }
                    (_, 2) => {
                        let slen = read_proto_varint(sub, &mut sp_pos)? as usize;
                        sp_pos = sp_pos.checked_add(slen)?;
                    }
                    (_, 5) => {
                        sp_pos = sp_pos.checked_add(4)?;
                    }
                    _ => return None,
                }
            }
            if let Some(p) = piece {
                vocab.insert(p, tid);
                scores.insert(tid, score);
            }
            tid = tid.saturating_add(1);
        } else {
            match wire {
                0 => {
                    read_proto_varint(&data, &mut pos)?;
                }
                1 => {
                    pos = pos.checked_add(8)?;
                    if pos > data.len() {
                        return None;
                    }
                }
                2 => {
                    let len = read_proto_varint(&data, &mut pos)? as usize;
                    pos = pos.checked_add(len)?;
                    if pos > data.len() {
                        return None;
                    }
                }
                5 => {
                    pos = pos.checked_add(4)?;
                    if pos > data.len() {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    if vocab.is_empty() {
        return None;
    }
    let bos_id = sp
        .bos_id
        .or_else(|| sp.bos_str.as_deref().and_then(|s| vocab.get(s).copied()))
        .or_else(|| vocab.get("<s>").copied());
    let eos_id = sp
        .eos_id
        .or_else(|| sp.eos_str.as_deref().and_then(|s| vocab.get(s).copied()))
        .or_else(|| vocab.get("</s>").copied());
    Some(Box::new(SentencePieceTokenizer::new(
        vocab, scores, bos_id, eos_id,
    )))
}

fn load_vocab_txt(dir: &Path, sp: &HfSpecialConfig) -> Option<Box<dyn Tokenizer>> {
    let raw = fs::read_to_string(dir.join("vocab.txt")).ok()?;
    let lines: Vec<&str> = raw.split('\n').collect();
    let mut vocab = HashMap::with_capacity(lines.len());
    for (idx, line) in lines.iter().enumerate() {
        let tok = line.strip_suffix('\r').unwrap_or(line);
        if tok.is_empty() && idx + 1 == lines.len() {
            continue;
        }
        vocab.insert(tok.to_string(), idx as TokenId);
    }
    if vocab.is_empty() {
        return None;
    }
    let bos_id = sp
        .bos_id
        .or_else(|| sp.bos_str.as_deref().and_then(|s| vocab.get(s).copied()))
        .or_else(|| vocab.get("[CLS]").copied());
    let eos_id = sp
        .eos_id
        .or_else(|| sp.eos_str.as_deref().and_then(|s| vocab.get(s).copied()))
        .or_else(|| vocab.get("[SEP]").copied());
    Some(Box::new(WordPieceTokenizer::new(
        vocab,
        "[UNK]".to_string(),
        "##".to_string(),
        200,
        bos_id,
        eos_id,
    )))
}

/// Loads a HuggingFace tokenizer (`tokenizer.json`, `tiktoken.model`, `vocab.json`+`merges.txt`,
/// `tokenizer.model`, or `vocab.txt`) along with `bos_token_id` / `eos_token_id` from
/// `config.json` (root or `text_config`) and `tokenizer_config.json`.
pub fn load_hf_tokenizer(dir: &Path) -> Option<Box<dyn Tokenizer>> {
    let sp = read_hf_special_config(dir);
    let tok_path = dir.join("tokenizer.json");
    let raw = match fs::read_to_string(&tok_path) {
        Ok(s) => s,
        Err(_) => {
            return load_tiktoken_model(dir, &sp)
                .or_else(|| load_vocab_json_merges(dir, &sp))
                .or_else(|| load_sentencepiece_model(dir, &sp))
                .or_else(|| load_vocab_txt(dir, &sp));
        }
    };
    let val: Value = serde_json::from_str(&raw).ok()?;
    let model = val.get("model")?;

    let mut added_all = HashMap::new();
    let mut special_tokens = HashMap::new();
    if let Some(arr) = val.get("added_tokens").and_then(|v| v.as_array()) {
        for entry in arr {
            if let (Some(id), Some(content)) = (
                entry.get("id").and_then(|v| v.as_u64()),
                entry.get("content").and_then(|v| v.as_str()),
            ) {
                let tid = id as TokenId;
                added_all.insert(content.to_string(), tid);
                if entry
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    special_tokens.insert(content.to_string(), tid);
                }
            }
        }
    }

    let explicit_type = model
        .get("type")
        .and_then(|v| v.as_str())
        .map(str::to_ascii_lowercase);
    let inferred_type = match explicit_type.as_deref() {
        Some(t) if !t.is_empty() => t,
        _ => {
            if model.get("vocab").is_some_and(Value::is_array) {
                "unigram"
            } else {
                "bpe"
            }
        }
    };

    let resolve_ids = |vocab: &HashMap<String, TokenId>| -> (Option<TokenId>, Option<TokenId>) {
        let bos = sp
            .bos_id
            .or_else(|| sp.bos_str.as_deref().and_then(|s| vocab.get(s).copied()));
        let eos = sp
            .eos_id
            .or_else(|| sp.eos_str.as_deref().and_then(|s| vocab.get(s).copied()));
        (bos, eos)
    };

    match inferred_type {
        "unigram" => {
            let arr = model.get("vocab")?.as_array()?;
            let mut vocab = HashMap::with_capacity(arr.len() + added_all.len());
            let mut scores = HashMap::with_capacity(arr.len() + added_all.len());
            for (idx, entry) in arr.iter().enumerate() {
                let pair = entry.as_array()?;
                let piece = pair.first()?.as_str()?;
                let score = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let tid = idx as TokenId;
                vocab.insert(piece.to_string(), tid);
                scores.insert(tid, score);
            }
            for (k, id) in added_all {
                vocab.entry(k).or_insert(id);
                scores.entry(id).or_insert(0.0);
            }
            let (bos_id, eos_id) = resolve_ids(&vocab);
            Some(Box::new(SentencePieceTokenizer::new(
                vocab, scores, bos_id, eos_id,
            )))
        }
        "wordpiece" => {
            let vocab_obj = model.get("vocab")?.as_object()?;
            let mut vocab = HashMap::with_capacity(vocab_obj.len() + added_all.len());
            for (k, v) in vocab_obj {
                if let Some(id) = v.as_u64() {
                    vocab.insert(k.clone(), id as TokenId);
                }
            }
            for (k, id) in added_all {
                vocab.entry(k).or_insert(id);
            }
            let unk_token = model
                .get("unk_token")
                .and_then(|v| v.as_str())
                .unwrap_or("[UNK]")
                .to_string();
            let continuing_prefix = model
                .get("continuing_subword_prefix")
                .and_then(|v| v.as_str())
                .unwrap_or("##")
                .to_string();
            let max_chars = model
                .get("max_input_chars_per_word")
                .and_then(|v| v.as_u64())
                .unwrap_or(200) as usize;
            let (bos_id, eos_id) = resolve_ids(&vocab);
            Some(Box::new(WordPieceTokenizer::new(
                vocab,
                unk_token,
                continuing_prefix,
                max_chars,
                bos_id,
                eos_id,
            )))
        }
        _ => {
            let vocab_obj = model.get("vocab")?.as_object()?;
            let mut vocab = HashMap::with_capacity(vocab_obj.len() + added_all.len());
            for (k, v) in vocab_obj {
                if let Some(id) = v.as_u64() {
                    vocab.insert(k.clone(), id as TokenId);
                }
            }
            for (k, id) in added_all {
                vocab.entry(k).or_insert(id);
            }
            let mut merges = HashMap::new();
            if let Some(merge_arr) = model.get("merges").and_then(|m| m.as_array()) {
                for (rank, entry) in merge_arr.iter().enumerate() {
                    if let Some(s) = entry.as_str() {
                        if let Some((a, b)) = s.split_once(' ') {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    } else if let Some(pair) = entry.as_array() {
                        if pair.len() == 2 {
                            if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                                merges.insert((a.to_string(), b.to_string()), rank);
                            }
                        }
                    }
                }
            }
            let (bos_id, eos_id) = resolve_ids(&vocab);
            let mut tok = BpeTokenizer::with_special_tokens(
                vocab,
                merges,
                special_tokens,
                bos_id,
                eos_id,
            );
            if let Some(pre) = detect_hf_pre_tokenizer(&val) {
                tok = tok.with_pre_tokenizer(pre);
            }
            Some(Box::new(tok))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "air_tok_test_{}_{}_{}",
                name,
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_load_hf_bpe_with_added_tokens_and_nested_text_config() {
        let dir = TempDir::new("bpe");
        fs::write(
            dir.0.join("config.json"),
            json!({
                "model_type": "qwen3_5",
                "text_config": { "bos_token_id": 10, "eos_token_id": [11, 12] }
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            dir.0.join("tokenizer.json"),
            json!({
                "model": {
                    "type": "BPE",
                    "vocab": { "h": 0, "i": 1, "hi": 2, "\u{0120}": 3, "\u{0120}hi": 4 },
                    "merges": [["h", "i"], "\u{0120} hi"]
                },
                "added_tokens": [
                    { "id": 10, "content": "<|im_start|>", "special": true },
                    { "id": 11, "content": "<|im_end|>", "special": true }
                ]
            })
            .to_string(),
        )
        .unwrap();

        let tok = load_hf_tokenizer(&dir.0).expect("load bpe");
        assert_eq!(tok.bos_token_id(), Some(10));
        assert_eq!(tok.eos_token_id(), Some(11));
        assert_eq!(tok.vocab_size(), 7);
        let ids = tok.encode("<|im_start|>hi hi<|im_end|>", false).unwrap();
        assert_eq!(ids, vec![10, 2, 4, 11]);
        assert_eq!(tok.decode(&ids).unwrap(), "hi hi");
    }

    #[test]
    fn test_load_hf_unigram_and_tokenizer_config_fallback() {
        let dir = TempDir::new("unigram");
        fs::write(
            dir.0.join("tokenizer_config.json"),
            json!({ "bos_token": "<s>", "eos_token": { "content": "</s>" } }).to_string(),
        )
        .unwrap();
        fs::write(
            dir.0.join("tokenizer.json"),
            json!({
                "model": {
                    "type": "Unigram",
                    "vocab": [
                        ["<unk>", 0.0],
                        ["<s>", 0.0],
                        ["</s>", 0.0],
                        ["\u{2581}a", -0.5],
                        ["\u{2581}ab", -5.0],
                        ["bc", -0.5],
                        ["c", -5.0]
                    ]
                }
            })
            .to_string(),
        )
        .unwrap();

        let tok = load_hf_tokenizer(&dir.0).expect("load unigram");
        assert_eq!(tok.bos_token_id(), Some(1));
        assert_eq!(tok.eos_token_id(), Some(2));
        let ids = tok.encode("abc", true).unwrap();
        assert_eq!(ids, vec![1, 3, 5, 2]);
        assert_eq!(tok.decode(&ids).unwrap(), "abc");
    }

    #[test]
    fn test_load_hf_wordpiece() {
        let dir = TempDir::new("wordpiece");
        fs::write(
            dir.0.join("tokenizer.json"),
            json!({
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "continuing_subword_prefix": "##",
                    "vocab": {
                        "[UNK]": 0,
                        "[CLS]": 101,
                        "[SEP]": 102,
                        "play": 1,
                        "##ing": 2,
                        "hello": 3,
                        ",": 4
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            dir.0.join("tokenizer_config.json"),
            json!({ "bos_token_id": 101, "eos_token_id": 102 }).to_string(),
        )
        .unwrap();

        let tok = load_hf_tokenizer(&dir.0).expect("load wordpiece");
        let ids = tok.encode("Hello, playing", true).unwrap();
        assert_eq!(ids, vec![101, 3, 4, 1, 2, 102]);
        assert_eq!(tok.decode(&ids).unwrap(), "hello , playing");
    }

    #[test]
    fn test_load_hf_tiktoken_model_fallback() {
        let dir = TempDir::new("tiktoken");
        // Base64: "YQ==" -> "a", "Yg==" -> "b", "YWI=" -> "ab"
        fs::write(dir.0.join("tiktoken.model"), "YQ== 0\nYg== 1\nYWI= 2\n").unwrap();
        fs::write(
            dir.0.join("tokenizer_config.json"),
            json!({
                "bos_token_id": 100,
                "eos_token_id": 101,
                "added_tokens_decoder": {
                    "100": { "content": "<|begin_of_text|>" },
                    "101": { "content": "<|end_of_text|>" }
                }
            })
            .to_string(),
        )
        .unwrap();

        let tok = load_hf_tokenizer(&dir.0).expect("load tiktoken.model");
        assert_eq!(tok.bos_token_id(), Some(100));
        assert_eq!(tok.eos_token_id(), Some(101));
        assert_eq!(tok.encode("ab", false).unwrap(), vec![2]);
        assert_eq!(tok.decode(&[2]).unwrap(), "ab");
    }

    #[test]
    fn test_pre_tokenizers_and_extra_hf_loaders() {
        // Pre-tokenizer splits contractions, digits (Qwen2 single vs Llama3 1-3), and punct
        assert_eq!(
            pre_tokenize(PreTokenizerKind::Gpt2, "don't 1234!"),
            vec!["don", "'t", " 1234", "!"]
        );
        assert_eq!(
            pre_tokenize(PreTokenizerKind::Llama3, "12345"),
            vec!["123", "45"]
        );
        assert_eq!(
            pre_tokenize(PreTokenizerKind::Qwen2, "1234"),
            vec!["1", "2", "3", "4"]
        );

        // vocab.json + merges.txt fallback
        let dir_bpe = TempDir::new("vocab_merges");
        fs::write(
            dir_bpe.0.join("vocab.json"),
            r#"{"a":0,"b":1,"ab":2,"<|e|>":3}"#,
        )
        .unwrap();
        fs::write(dir_bpe.0.join("merges.txt"), "#version: 0.2\na b\n").unwrap();
        fs::write(
            dir_bpe.0.join("tokenizer_config.json"),
            r#"{"eos_token":"<|e|>"}"#,
        )
        .unwrap();
        let tb = load_hf_tokenizer(&dir_bpe.0).expect("load vocab.json+merges.txt");
        assert_eq!(tb.encode("ab", false).unwrap(), vec![2]);

        // vocab.txt fallback
        let dir_wp = TempDir::new("vocab_txt");
        fs::write(dir_wp.0.join("vocab.txt"), "[UNK]\n[CLS]\n[SEP]\nhello\n").unwrap();
        let tw = load_hf_tokenizer(&dir_wp.0).expect("load vocab.txt");
        assert_eq!(tw.encode("hello", false).unwrap(), vec![3]);
        assert_eq!(tw.bos_token_id(), Some(1));
        assert_eq!(tw.eos_token_id(), Some(2));

        // minimal protobuf tokenizer.model fallback (field 1 len-delim SentencePiece{piece, score})
        let enc_sp = |piece: &str, score: f32| -> Vec<u8> {
            let mut sub = Vec::new();
            sub.push(0x0A); // field 1, wire 2
            sub.push(piece.len() as u8);
            sub.extend_from_slice(piece.as_bytes());
            sub.push(0x15); // field 2, wire 5
            sub.extend_from_slice(&score.to_le_bytes());
            let mut outer = vec![0x0A, sub.len() as u8];
            outer.extend(sub);
            outer
        };
        let dir_sp = TempDir::new("sp_model");
        let mut pb = Vec::new();
        pb.extend(enc_sp("<s>", 0.0));
        pb.extend(enc_sp("</s>", 0.0));
        pb.extend(enc_sp("\u{2581}hi", -0.5));
        fs::write(dir_sp.0.join("tokenizer.model"), pb).unwrap();
        let tsp = load_hf_tokenizer(&dir_sp.0).expect("load tokenizer.model");
        assert_eq!(tsp.bos_token_id(), Some(0));
        assert_eq!(tsp.eos_token_id(), Some(1));
        assert_eq!(tsp.encode("hi", false).unwrap(), vec![2]);

        // Verify explicit `"special": false` stays out of `added_decoder_specials`.
        let dir_sp_cfg = TempDir::new("special_false");
        fs::write(
            dir_sp_cfg.0.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"10":{"content":"<sp>","special":true},"11":{"content":"reg","special":false}}}"#,
        )
        .unwrap();
        let parsed = read_hf_special_config(&dir_sp_cfg.0);
        assert!(parsed.added_decoder_specials.contains_key("<sp>"));
        assert!(!parsed.added_decoder_specials.contains_key("reg"));
        assert_eq!(parsed.added_decoder_regular.get("reg"), Some(&11));
    }
}
