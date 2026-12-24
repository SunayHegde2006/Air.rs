use super::{AcceptanceTracker, SpeculativeStrategy};
use air_core::types::TokenId;
use std::collections::HashMap;

pub struct NgramStrategy {
    n: usize,
    transitions: HashMap<TokenId, TokenId>,
    tracker: AcceptanceTracker,
}

impl NgramStrategy {
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(1),
            transitions: HashMap::new(),
            tracker: AcceptanceTracker::default(),
        }
    }

    fn learn_transitions(&mut self, history: &[TokenId]) {
        for pair in history.windows(2) {
            self.transitions.insert(pair[0], pair[1]);
        }
    }
}

impl SpeculativeStrategy for NgramStrategy {
    fn name(&self) -> &'static str {
        "N-gram"
    }

    fn has_real_weights(&self) -> bool {
        true // training-free prompt suffix lookup
    }

    fn generate_draft(&mut self, history: &[TokenId], gamma: usize) -> Vec<TokenId> {
        if !self.tracker.is_enabled() || history.is_empty() || gamma == 0 {
            return Vec::new();
        }
        self.learn_transitions(history);

        let max_k = self.n.min(history.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            let pattern = &history[history.len() - k..];
            // Search from most recent occurrence backwards
            let limit = history.len() - k;
            for i in (0..limit).rev() {
                if &history[i..i + k] == pattern {
                    let start = i + k;
                    if start < history.len() {
                        let mut draft = Vec::with_capacity(gamma);
                        let mut cursor = start;
                        while draft.len() < gamma && cursor < history.len() {
                            draft.push(history[cursor]);
                            cursor += 1;
                        }
                        while draft.len() < gamma {
                            let prev = *draft.last().unwrap();
                            if let Some(&next) = self.transitions.get(&prev) {
                                draft.push(next);
                            } else {
                                break;
                            }
                        }
                        return draft;
                    }
                }
            }
        }

        // Unigram transition fallback when suffix has appeared earlier
        let mut draft = Vec::with_capacity(gamma);
        let mut cur = *history.last().unwrap();
        while draft.len() < gamma {
            if let Some(&next) = self.transitions.get(&cur) {
                draft.push(next);
                cur = next;
            } else {
                break;
            }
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
