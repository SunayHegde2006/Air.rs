use super::{AcceptanceTracker, SpeculativeStrategy};
use air_core::types::TokenId;
use std::collections::{HashMap, VecDeque};

/// Jacobi / N-gram Pool Lookahead Speculative Strategy.
/// Collects candidate n-grams from Jacobi decoding trajectories and prompt history,
/// indexing them by anchor token for parallel verification.
pub struct LookaheadStrategy {
    ngram_size: usize,
    max_pool_per_key: usize,
    ngram_pool: HashMap<TokenId, VecDeque<Vec<TokenId>>>,
    tracker: AcceptanceTracker,
}

impl Default for LookaheadStrategy {
    fn default() -> Self {
        Self::new(4, 16)
    }
}

impl LookaheadStrategy {
    pub fn new(ngram_size: usize, max_pool_per_key: usize) -> Self {
        Self {
            ngram_size: ngram_size.max(2),
            max_pool_per_key: max_pool_per_key.max(1),
            ngram_pool: HashMap::new(),
            tracker: AcceptanceTracker::default(),
        }
    }

    /// Inserts candidate trajectories (e.g. from Jacobi iterations or past history)
    /// into the lookahead n-gram pool.
    pub fn add_trajectory(&mut self, tokens: &[TokenId]) {
        if tokens.len() < 2 {
            return;
        }
        let win = self.ngram_size.min(tokens.len());
        for i in 0..tokens.len().saturating_sub(1) {
            let key = tokens[i];
            let end = (i + win).min(tokens.len());
            let suffix = tokens[i + 1..end].to_vec();
            if suffix.is_empty() {
                continue;
            }
            let entry = self.ngram_pool.entry(key).or_default();
            if !entry.iter().any(|existing| existing == &suffix) {
                if entry.len() >= self.max_pool_per_key {
                    entry.pop_front();
                }
                entry.push_back(suffix);
            }
        }
    }

    pub fn pool_len(&self) -> usize {
        self.ngram_pool.values().map(VecDeque::len).sum()
    }

    /// Records a parallel Jacobi iteration window alongside the verified target output.
    pub fn record_jacobi_window(
        &mut self,
        anchor: TokenId,
        draft_window: &[TokenId],
        verified_tokens: &[TokenId],
    ) {
        let mut seq = Vec::with_capacity(1 + draft_window.len());
        seq.push(anchor);
        seq.extend_from_slice(draft_window);
        self.add_trajectory(&seq);
        if !verified_tokens.is_empty() {
            let mut vseq = Vec::with_capacity(1 + verified_tokens.len());
            vseq.push(anchor);
            vseq.extend_from_slice(verified_tokens);
            self.add_trajectory(&vseq);
        }
    }
}

impl SpeculativeStrategy for LookaheadStrategy {
    fn name(&self) -> &'static str {
        "Lookahead"
    }

    fn has_real_weights(&self) -> bool {
        true // training-free Jacobi n-gram cache
    }

    fn generate_draft(&mut self, history: &[TokenId], gamma: usize) -> Vec<TokenId> {
        if !self.tracker.is_enabled() || history.is_empty() || gamma == 0 {
            return Vec::new();
        }

        // Update n-gram pool from observed prefix
        let tail_start = history.len().saturating_sub(self.ngram_size * 4);
        let tail_slice = history[tail_start..].to_vec();
        self.add_trajectory(&tail_slice);

        let last_tok = *history.last().unwrap();
        let Some(candidates) = self.ngram_pool.get(&last_tok) else {
            return Vec::new();
        };

        // Pick the most recent / longest candidate sequence
        let best = candidates
            .iter()
            .rev()
            .max_by_key(|c| c.len())
            .cloned()
            .unwrap_or_default();

        let mut draft: Vec<TokenId> = best.into_iter().take(gamma).collect();
        // Extend along pool chain if gamma > ngram_size - 1
        while draft.len() < gamma {
            let cur = *draft.last().unwrap();
            if let Some(next_list) = self.ngram_pool.get(&cur) {
                if let Some(first_tok) = next_list.back().and_then(|v| v.first()).copied() {
                    draft.push(first_tok);
                    continue;
                }
            }
            break;
        }
        draft
    }

    fn observe_accepted(&mut self, drafted: usize, accepted: usize) {
        self.tracker.record_counts(drafted, accepted);
    }

    fn is_enabled(&self) -> bool {
        self.tracker.is_enabled()
    }

    fn acceptance_rate(&self) -> f32 {
        self.tracker.average()
    }
}
