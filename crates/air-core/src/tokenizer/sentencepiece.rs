use super::Tokenizer;
use crate::error::Result;
use crate::types::TokenId;
use std::collections::HashMap;

pub struct SentencePieceTokenizer {
    vocab: HashMap<String, TokenId>,
    decoder: HashMap<TokenId, String>,
    scores: HashMap<TokenId, f32>,
    bos_id: Option<TokenId>,
    eos_id: Option<TokenId>,
    max_piece_len: usize,
}

impl SentencePieceTokenizer {
    pub fn new(
        vocab: HashMap<String, TokenId>,
        scores: HashMap<TokenId, f32>,
        bos_id: Option<TokenId>,
        eos_id: Option<TokenId>,
    ) -> Self {
        let decoder = vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        let max_piece_len = vocab
            .keys()
            .map(|k| k.chars().count())
            .max()
            .unwrap_or(16)
            .max(1);
        Self {
            vocab,
            decoder,
            scores,
            bos_id,
            eos_id,
            max_piece_len,
        }
    }
}

impl Tokenizer for SentencePieceTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let mut tokens = Vec::new();
        if add_special_tokens {
            if let Some(bos) = self.bos_id {
                tokens.push(bos);
            }
        }

        if !text.is_empty() {
            let formatted = if text.starts_with('\u{2581}') {
                text.replace(' ', "\u{2581}")
            } else {
                format!("\u{2581}{}", text.replace(' ', "\u{2581}"))
            };
            let chars: Vec<char> = formatted.chars().collect();
            let n = chars.len();

            let mut best_score = vec![f32::NEG_INFINITY; n + 1];
            let mut back: Vec<Option<(usize, Option<TokenId>)>> = vec![None; n + 1];
            best_score[0] = 0.0;

            for i in 0..n {
                if best_score[i] == f32::NEG_INFINITY {
                    continue;
                }
                let max_len = (n - i).min(self.max_piece_len);
                let mut matched_single = false;
                for len in 1..=max_len {
                    let sub: String = chars[i..i + len].iter().collect();
                    if let Some(&id) = self.vocab.get(&sub) {
                        if len == 1 {
                            matched_single = true;
                        }
                        let piece_score = self.scores.get(&id).copied().unwrap_or(0.0);
                        let cand = best_score[i] + piece_score;
                        if cand > best_score[i + len] {
                            best_score[i + len] = cand;
                            back[i + len] = Some((i, Some(id)));
                        }
                    }
                }
                if !matched_single {
                    let fallback_score = best_score[i] - 1e6;
                    if fallback_score > best_score[i + 1] {
                        let unk_id = self.vocab.get("<unk>").copied();
                        best_score[i + 1] = fallback_score;
                        back[i + 1] = Some((i, unk_id));
                    }
                }
            }

            let mut reversed = Vec::new();
            let mut pos = n;
            while pos > 0 {
                let Some((prev, maybe_id)) = back[pos] else {
                    break;
                };
                if let Some(id) = maybe_id {
                    reversed.push(id);
                } else {
                    // Emit UTF-8 byte fallback tokens if available in vocab
                    let mut utf8_buf = [0u8; 4];
                    let bytes = chars[prev].encode_utf8(&mut utf8_buf).as_bytes();
                    for &b in bytes.iter().rev() {
                        let key = format!("<0x{b:02X}>");
                        if let Some(&id) = self.vocab.get(&key) {
                            reversed.push(id);
                        }
                    }
                }
                pos = prev;
            }
            reversed.reverse();
            tokens.extend(reversed);
        }

        if add_special_tokens {
            if let Some(eos) = self.eos_id {
                tokens.push(eos);
            }
        }

        Ok(tokens)
    }

    fn decode(&self, tokens: &[TokenId]) -> Result<String> {
        let mut raw_bytes = Vec::new();
        for &token in tokens {
            if Some(token) == self.bos_id || Some(token) == self.eos_id {
                continue;
            }
            if let Some(piece) = self.decoder.get(&token) {
                if let Some(hex) = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                    if hex.len() == 2 {
                        if let Ok(b) = u8::from_str_radix(hex, 16) {
                            raw_bytes.push(b);
                            continue;
                        }
                    }
                }
                raw_bytes.extend_from_slice(piece.replace('\u{2581}', " ").as_bytes());
            }
        }
        let s = String::from_utf8_lossy(&raw_bytes);
        Ok(s.strip_prefix(' ').unwrap_or(&s).to_string())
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
