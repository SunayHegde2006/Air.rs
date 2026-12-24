use super::pre_tokenizer::{pre_tokenize, PreTokenizerKind};
use super::Tokenizer;
use crate::error::Result;
use crate::types::TokenId;
use std::collections::HashMap;

pub struct TiktokenTokenizer {
    encoder: HashMap<Vec<u8>, TokenId>,
    decoder: HashMap<TokenId, Vec<u8>>,
    special_tokens: HashMap<String, TokenId>,
    special_decoder: HashMap<TokenId, String>,
    sorted_specials: Vec<(String, TokenId)>,
    max_token_len: usize,
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    pre_tokenizer: Option<PreTokenizerKind>,
}

impl TiktokenTokenizer {
    pub fn new(
        encoder: HashMap<Vec<u8>, TokenId>,
        special_tokens: HashMap<String, TokenId>,
        bos_id: Option<TokenId>,
        eos_id: Option<TokenId>,
    ) -> Self {
        let decoder = encoder.iter().map(|(k, v)| (*v, k.clone())).collect();
        let special_decoder = special_tokens
            .iter()
            .map(|(k, v)| (*v, k.clone()))
            .collect();
        let mut sorted_specials: Vec<(String, TokenId)> = special_tokens
            .iter()
            .filter(|(k, _)| !k.is_empty())
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        sorted_specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let max_token_len = encoder.keys().map(|k| k.len()).max().unwrap_or(32).max(1);

        Self {
            encoder,
            decoder,
            special_tokens,
            special_decoder,
            sorted_specials,
            max_token_len,
            bos_id,
            eos_id,
            pre_tokenizer: None,
        }
    }

    pub fn with_pre_tokenizer(mut self, kind: PreTokenizerKind) -> Self {
        self.pre_tokenizer = Some(kind);
        self
    }

    fn encode_ordinary_bytes(&self, bytes: &[u8], out: &mut Vec<TokenId>) {
        if bytes.is_empty() {
            return;
        }
        if let Some(&id) = self.encoder.get(bytes) {
            out.push(id);
            return;
        }

        // Standard Tiktoken BPE pair merge where TokenId is the merge rank (lower = earlier).
        let mut parts: Vec<Vec<u8>> = bytes.iter().map(|&b| vec![b]).collect();
        while parts.len() >= 2 {
            let mut best_rank = TokenId::MAX;
            let mut best_idx: Option<usize> = None;

            for i in 0..(parts.len() - 1) {
                let mut merged = Vec::with_capacity(parts[i].len() + parts[i + 1].len());
                merged.extend_from_slice(&parts[i]);
                merged.extend_from_slice(&parts[i + 1]);
                if let Some(&rank) = self.encoder.get(&merged) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }

            let Some(idx) = best_idx else {
                break;
            };
            let right = parts.remove(idx + 1);
            parts[idx].extend_from_slice(&right);
        }

        // Emit merged parts; if any contiguous unmerged bytes remain (e.g. partial vocab),
        // fall back to greedy longest-match over those bytes.
        let mut i = 0;
        while i < parts.len() {
            if let Some(&id) = self.encoder.get(&parts[i]) {
                out.push(id);
                i += 1;
            } else {
                let mut raw = Vec::new();
                while i < parts.len() && !self.encoder.contains_key(&parts[i]) {
                    raw.extend_from_slice(&parts[i]);
                    i += 1;
                }
                self.greedy_longest_match(&raw, out);
            }
        }
    }

    fn greedy_longest_match(&self, bytes: &[u8], out: &mut Vec<TokenId>) {
        let mut pos = 0;
        while pos < bytes.len() {
            let mut matched = false;
            let max_len = (bytes.len() - pos).min(self.max_token_len);
            for len in (1..=max_len).rev() {
                if let Some(&id) = self.encoder.get(&bytes[pos..pos + len]) {
                    out.push(id);
                    pos += len;
                    matched = true;
                    break;
                }
            }
            if !matched {
                pos += 1;
            }
        }
    }
}

impl Tokenizer for TiktokenTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let mut tokens = Vec::new();
        if add_special_tokens {
            if let Some(bos) = self.bos_id {
                tokens.push(bos);
            }
        }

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
                    let span = &text[normal_start..pos];
                    if let Some(kind) = self.pre_tokenizer {
                        for chunk in pre_tokenize(kind, span) {
                            self.encode_ordinary_bytes(chunk.as_bytes(), &mut tokens);
                        }
                    } else {
                        self.encode_ordinary_bytes(span.as_bytes(), &mut tokens);
                    }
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
            let span = &text[normal_start..];
            if let Some(kind) = self.pre_tokenizer {
                for chunk in pre_tokenize(kind, span) {
                    self.encode_ordinary_bytes(chunk.as_bytes(), &mut tokens);
                }
            } else {
                self.encode_ordinary_bytes(span.as_bytes(), &mut tokens);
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
        let mut res_bytes = Vec::new();
        for &token in tokens {
            if Some(token) == self.bos_id || Some(token) == self.eos_id {
                continue;
            }
            if let Some(b) = self.decoder.get(&token) {
                res_bytes.extend_from_slice(b);
            } else if let Some(s) = self.special_decoder.get(&token) {
                res_bytes.extend_from_slice(s.as_bytes());
            }
        }
        Ok(String::from_utf8_lossy(&res_bytes).to_string())
    }

    fn vocab_size(&self) -> usize {
        self.encoder.len() + self.special_tokens.len()
    }

    fn bos_token_id(&self) -> Option<TokenId> {
        self.bos_id
    }

    fn eos_token_id(&self) -> Option<TokenId> {
        self.eos_id
    }
}
