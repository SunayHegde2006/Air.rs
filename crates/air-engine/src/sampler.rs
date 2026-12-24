use crate::fsm_grammar::FsmGrammarEngine;
use air_core::types::TokenId;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            seed: None,
        }
    }
}

pub struct Sampler {
    pub params: SamplingParams,
    pub grammar_fsm: Option<FsmGrammarEngine>,
    rng_state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self {
            params,
            grammar_fsm: None,
            rng_state: seed,
        }
    }

    pub fn with_grammar(params: SamplingParams, grammar_fsm: FsmGrammarEngine) -> Self {
        let seed = params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self {
            params,
            grammar_fsm: Some(grammar_fsm),
            rng_state: seed,
        }
    }

    pub fn with_seed(mut params: SamplingParams, seed: u64) -> Self {
        params.seed = Some(seed);
        Self {
            params,
            grammar_fsm: None,
            rng_state: seed,
        }
    }

    pub fn set_seed(&mut self, seed: u64) {
        self.params.seed = Some(seed);
        self.rng_state = seed;
    }

    pub fn sample_next(&mut self, logits: &mut [f32], history: &[TokenId]) -> TokenId {
        if let Some(fsm) = self.grammar_fsm.as_mut() {
            fsm.update_allowed_tokens(history);
            fsm.apply_mask(logits);
        }
        let u = next_uniform_f32(&mut self.rng_state);
        Self::sample_with_uniform(logits, history, &self.params, u)
    }

    pub fn sample(logits: &mut [f32], history: &[TokenId], params: &SamplingParams) -> TokenId {
        let mut state = params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15)
            ^ ((history.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        if let Some(&last) = history.last() {
            state ^= (last as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        let u = next_uniform_f32(&mut state);
        Self::sample_with_uniform(logits, history, params, u)
    }

    /// Computes filtered `(token_id, normalized_prob)` candidates after applying
    /// repetition penalty, temperature, softmax, `min_p`, `top_k`, and `top_p`.
    pub fn filtered_distribution(
        logits: &mut [f32],
        history: &[TokenId],
        params: &SamplingParams,
    ) -> Vec<(usize, f32)> {
        if logits.is_empty() {
            return Vec::new();
        }

        // 1. Repetition penalty (once per unique token in history)
        if params.repetition_penalty != 1.0 && params.repetition_penalty > 0.0 {
            let mut seen = HashSet::with_capacity(history.len());
            for &token in history {
                if !seen.insert(token) {
                    continue;
                }
                let idx = token as usize;
                if idx < logits.len() && logits[idx].is_finite() {
                    if logits[idx] > 0.0 {
                        logits[idx] /= params.repetition_penalty;
                    } else {
                        logits[idx] *= params.repetition_penalty;
                    }
                }
            }
        }

        // 2. Greedy mode (temperature <= 0)
        if params.temperature <= 0.0 {
            let best = argmax_finite(logits);
            return vec![(best, 1.0)];
        }

        // 3. Temperature scaling
        let inv_temp = 1.0 / params.temperature;
        for logit in logits.iter_mut() {
            if logit.is_finite() {
                *logit *= inv_temp;
            }
        }

        // 4. Numerically safe softmax (handling -inf / all-masked)
        safe_softmax(logits);

        // 5. Collect surviving positive finite probabilities and sort descending
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &p)| p.is_finite() && p > 0.0)
            .map(|(i, &p)| (i, p))
            .collect();

        if candidates.is_empty() {
            return vec![(0, 1.0)];
        }

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 6. Min-P filtering relative to top token probability
        if params.min_p > 0.0 {
            let threshold = candidates[0].1 * params.min_p;
            let keep = candidates
                .iter()
                .take_while(|&&(_, p)| p >= threshold)
                .count()
                .max(1);
            candidates.truncate(keep);
        }

        // 7. Top-K truncation
        if params.top_k > 0 && candidates.len() > params.top_k {
            candidates.truncate(params.top_k);
        }

        // 8. Top-P (nucleus) truncation
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0_f32;
            let mut keep = 0usize;
            for &(_, p) in &candidates {
                cum += p;
                keep += 1;
                if cum >= params.top_p {
                    break;
                }
            }
            candidates.truncate(keep.max(1));
        }

        // 9. Renormalize probabilities
        let sum: f32 = candidates.iter().map(|&(_, p)| p).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for (_, p) in &mut candidates {
                *p *= inv;
            }
        } else {
            let uniform = 1.0 / candidates.len() as f32;
            for (_, p) in &mut candidates {
                *p = uniform;
            }
        }

        candidates
    }

    fn sample_with_uniform(
        logits: &mut [f32],
        history: &[TokenId],
        params: &SamplingParams,
        u: f32,
    ) -> TokenId {
        if logits.is_empty() {
            return 0;
        }
        let candidates = Self::filtered_distribution(logits, history, params);
        if candidates.len() == 1 {
            return candidates[0].0 as TokenId;
        }

        let target = u.clamp(0.0, 0.999_999_94);
        let mut cdf = 0.0_f32;
        for &(idx, p) in &candidates {
            cdf += p;
            if target < cdf {
                return idx as TokenId;
            }
        }
        candidates.last().map_or(0, |&(idx, _)| idx as TokenId)
    }
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new(SamplingParams::default())
    }
}

fn argmax_finite(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn safe_softmax(logits: &mut [f32]) {
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);

    if !max_val.is_finite() {
        let uniform = if logits.is_empty() {
            0.0
        } else {
            1.0 / logits.len() as f32
        };
        logits.fill(uniform);
        return;
    }

    let mut sum = 0.0_f32;
    for v in logits.iter_mut() {
        if v.is_finite() {
            let e = (*v - max_val).exp();
            *v = e;
            sum += e;
        } else {
            *v = 0.0;
        }
    }

    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform_f32(state: &mut u64) -> f32 {
    let bits = splitmix64(state) >> 40; // 24-bit precision
    (bits as f32) / ((1u32 << 24) as f32)
}
