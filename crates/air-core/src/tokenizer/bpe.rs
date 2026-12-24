use super::pre_tokenizer::{pre_tokenize, PreTokenizerKind};
use super::Tokenizer;
use crate::error::Result;
use crate::types::TokenId;
use std::collections::HashMap;

pub struct BpeTokenizer {
    vocab: HashMap<String, TokenId>,
    decoder: HashMap<TokenId, String>,
    merges: HashMap<(String, String), usize>,
    special_decoder: HashMap<TokenId, String>,
    sorted_specials: Vec<(String, TokenId)>,
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    byte_level: bool,
    pre_tokenizer: PreTokenizerKind,
}

impl BpeTokenizer {
    pub fn new(
        vocab: HashMap<String, TokenId>,
        merges: HashMap<(String, String), usize>,
        bos_id: Option<TokenId>,
        eos_id: Option<TokenId>,
    ) -> Self {
        Self::with_special_tokens(vocab, merges, HashMap::new(), bos_id, eos_id)
    }

    pub fn with_special_tokens(
        mut vocab: HashMap<String, TokenId>,
        merges: HashMap<(String, String), usize>,
        special_tokens: HashMap<String, TokenId>,
        bos_id: Option<TokenId>,
        eos_id: Option<TokenId>,
    ) -> Self {
        for (tok, &id) in &special_tokens {
            vocab.entry(tok.clone()).or_insert(id);
        }
        let decoder = vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        let special_decoder = special_tokens
            .iter()
            .map(|(k, &v)| (v, k.clone()))
            .collect();
        let mut sorted_specials: Vec<(String, TokenId)> = special_tokens
            .into_iter()
            .filter(|(k, _)| !k.is_empty())
            .collect();
        sorted_specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let byte_level = vocab.contains_key("\u{0120}")
            || vocab.keys().any(|k| k.starts_with('\u{0120}'))
            || merges
                .keys()
                .any(|(a, b)| a.starts_with('\u{0120}') || b.starts_with('\u{0120}'));
        let pre_tokenizer = if byte_level {
            PreTokenizerKind::LeadingSpace
        } else {
            PreTokenizerKind::Whitespace
        };
        Self {
            vocab,
            decoder,
            merges,
            special_decoder,
            sorted_specials,
            bos_id,
            eos_id,
            byte_level,
            pre_tokenizer,
        }
    }

    pub fn with_pre_tokenizer(mut self, kind: PreTokenizerKind) -> Self {
        self.pre_tokenizer = kind;
        self
    }

    fn bpe_merge(&self, mut symbols: Vec<String>) -> Vec<String> {
        while symbols.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;

            for i in 0..(symbols.len() - 1) {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(key);
                    }
                }
            }

            let Some((a, b)) = best_pair else {
                break;
            };
            let merged = format!("{a}{b}");
            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == a && symbols[i + 1] == b {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = next;
        }
        symbols
    }

    fn push_piece(&self, piece: &str, out: &mut Vec<TokenId>) {
        if let Some(&id) = self.vocab.get(piece) {
            out.push(id);
            return;
        }
        for ch in piece.chars() {
            let s = ch.to_string();
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                for &b in s.as_bytes() {
                    let byte_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.vocab.get(&byte_tok) {
                        out.push(id);
                    }
                }
            }
        }
    }
}

fn byte_to_gpt2_char(b: u8) -> char {
    match b {
        33..=126 | 161..=172 | 174..=255 => b as char,
        _ => {
            let mut offset = 0u32;
            for x in 0..b {
                if !matches!(x, 33..=126 | 161..=172 | 174..=255) {
                    offset += 1;
                }
            }
            char::from_u32(256 + offset).unwrap_or(b as char)
        }
    }
}

fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let code = c as u32;
    if code <= 255 && matches!(code as u8, 33..=126 | 161..=172 | 174..=255) {
        return Some(code as u8);
    }
    if (256..324).contains(&code) {
        let target = code - 256;
        let mut count = 0u32;
        for b in 0u8..=255 {
            if !matches!(b, 33..=126 | 161..=172 | 174..=255) {
                if count == target {
                    return Some(b);
                }
                count += 1;
            }
        }
    }
    None
}

impl BpeTokenizer {
    fn encode_ordinary(&self, text: &str, tokens: &mut Vec<TokenId>) {
        if self.byte_level {
            for chunk in pre_tokenize(self.pre_tokenizer, text) {
                let symbols: Vec<String> = chunk
                    .as_bytes()
                    .iter()
                    .map(|&b| byte_to_gpt2_char(b).to_string())
                    .collect();
                for piece in self.bpe_merge(symbols) {
                    self.push_piece(&piece, tokens);
                }
            }
        } else {
            for word in pre_tokenize(self.pre_tokenizer, text) {
                let symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
                for piece in self.bpe_merge(symbols) {
                    self.push_piece(&piece, tokens);
                }
            }
        }
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let mut tokens = Vec::new();
        if add_special_tokens {
            if let Some(bos) = self.bos_id {
                tokens.push(bos);
            }
        }

        if self.sorted_specials.is_empty() {
            self.encode_ordinary(text, &mut tokens);
        } else {
            let mut pos = 0;
            let mut normal_start = 0;
            while pos < text.len() {
                let rest = &text[pos..];
                if let Some((sp_str, sp_id)) = self
                    .sorted_specials
                    .iter()
                    .find(|(s, _)| rest.starts_with(s.as_str()))
                {
                    if pos > normal_start {
                        self.encode_ordinary(&text[normal_start..pos], &mut tokens);
                    }
                    tokens.push(*sp_id);
                    pos += sp_str.len();
                    normal_start = pos;
                } else if let Some(ch) = rest.chars().next() {
                    pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            if normal_start < text.len() {
                self.encode_ordinary(&text[normal_start..], &mut tokens);
            }
        }

        if add_special_tokens {
            if let Some(eos) = self.eos_id {
                tokens.push(eos);
            }
        }

        Ok(tokens)
    }

    fn decode(&self, tokens: &[TokenId]) -> Result<String> {
        if self.byte_level {
            let mut raw_bytes = Vec::new();
            for &token in tokens {
                if Some(token) == self.bos_id || Some(token) == self.eos_id {
                    continue;
                }
                if let Some(sp) = self.special_decoder.get(&token) {
                    raw_bytes.extend_from_slice(sp.as_bytes());
                } else if let Some(piece) = self.decoder.get(&token) {
                    for ch in piece.chars() {
                        if let Some(b) = gpt2_char_to_byte(ch) {
                            raw_bytes.push(b);
                        } else {
                            raw_bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                    }
                }
            }
            return Ok(String::from_utf8_lossy(&raw_bytes).to_string());
        }

        let mut raw_bytes = Vec::new();
        for &token in tokens {
            if Some(token) == self.bos_id || Some(token) == self.eos_id {
                continue;
            }
            if let Some(word) = self.decoder.get(&token) {
                if let Some(hex) = word.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                    if hex.len() == 2 {
                        if let Ok(b) = u8::from_str_radix(hex, 16) {
                            raw_bytes.push(b);
                            continue;
                        }
                    }
                }
                raw_bytes.extend_from_slice(word.as_bytes());
            }
        }
        Ok(String::from_utf8_lossy(&raw_bytes).to_string())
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
