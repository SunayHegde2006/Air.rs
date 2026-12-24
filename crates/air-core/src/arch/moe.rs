use crate::arch::primitives::Router;
use crate::ops::math::softmax;
use std::collections::HashMap;

/// Decentralized Expert Parallelism (EP) and MoE routing engine.
#[derive(Debug, Clone)]
pub struct ExpertRouter {
    /// Map of `expert_id -> target GPU device_id`.
    pub partition_table: HashMap<usize, usize>,
    pub n_experts: usize,
    pub n_gpus: usize,
}

impl ExpertRouter {
    pub fn new(n_experts: usize, n_gpus: usize) -> Self {
        let gpus = n_gpus.max(1);
        let mut partition_table = HashMap::with_capacity(n_experts);
        for id in 0..n_experts {
            partition_table.insert(id, id % gpus);
        }
        Self {
            partition_table,
            n_experts,
            n_gpus: gpus,
        }
    }

    pub fn route_target_gpu(&self, expert_id: usize) -> usize {
        *self.partition_table.get(&expert_id).unwrap_or(&0)
    }

    /// Assigns a specific GPU device for `expert_id` in the partition table.
    pub fn set_target_gpu(&mut self, expert_id: usize, device_id: usize) {
        self.partition_table.insert(expert_id, device_id);
    }

    /// Route a single token's router logits according to `Router` policy.
    pub fn route(
        &self,
        router: &Router,
        logits: &[f32],
        k: usize,
        bias: Option<&[f32]>,
        normalize: bool,
        scaling_factor: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        match *router {
            Router::Softmax => route_topk_softmax(logits, k, normalize, scaling_factor),
            Router::SigmoidBias => route_sigmoid_bias(logits, bias, k, normalize, scaling_factor),
            Router::GroupLimitedGreedy {
                n_groups,
                topk_groups,
            } => route_group_limited_greedy(
                logits,
                bias,
                n_groups,
                topk_groups,
                k,
                normalize,
                scaling_factor,
            ),
        }
    }
}

/// Standard top-k softmax routing (Mixtral, Qwen3-MoE).
pub fn route_topk_softmax(
    logits: &[f32],
    k: usize,
    normalize: bool,
    scaling_factor: f32,
) -> (Vec<usize>, Vec<f32>) {
    if logits.is_empty() || k == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = k.min(logits.len());
    let mut probs = logits.to_vec();
    softmax(&mut probs);

    let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    indexed.sort_by(|(ia, a), (ib, b)| {
        b.partial_cmp(a)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    indexed.truncate(k);

    finalize_weights(indexed, normalize, scaling_factor)
}

/// Sigmoid routing with optional selection bias (DeepSeek-V3 / Gemma-4).
/// Selection uses `sigmoid(logit) + bias`, while output weights use unbiased `sigmoid(logit)`.
pub fn route_sigmoid_bias(
    logits: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    normalize: bool,
    scaling_factor: f32,
) -> (Vec<usize>, Vec<f32>) {
    if logits.is_empty() || k == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = k.min(logits.len());
    let scores: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();

    let mut indexed: Vec<(usize, f32, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let sel = s + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0);
            (i, sel, s)
        })
        .collect();

    indexed.sort_by(|(ia, sa, _), (ib, sb, _)| {
        sb.partial_cmp(sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    indexed.truncate(k);

    let chosen: Vec<(usize, f32)> = indexed.into_iter().map(|(i, _, w)| (i, w)).collect();
    finalize_weights(chosen, normalize, scaling_factor)
}

/// Group-limited greedy top-k routing (DeepSeek-V2 / V3).
/// When `bias` is `Some`, uses sigmoid scoring (V3); otherwise uses softmax scoring (V2).
pub fn route_group_limited_greedy(
    logits: &[f32],
    bias: Option<&[f32]>,
    n_groups: usize,
    topk_groups: usize,
    k: usize,
    normalize: bool,
    scaling_factor: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n_experts = logits.len();
    if n_experts == 0 || k == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = k.min(n_experts);
    let n_groups = n_groups.max(1).min(n_experts);
    let topk_groups = topk_groups.max(1).min(n_groups);

    let raw_scores: Vec<f32> = if bias.is_some() {
        logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
    } else {
        let mut p = logits.to_vec();
        softmax(&mut p);
        p
    };

    let sel_scores: Vec<f32> = raw_scores
        .iter()
        .enumerate()
        .map(|(i, &s)| s + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0))
        .collect();

    let group_size = n_experts.div_ceil(n_groups);
    let mut group_scores: Vec<(usize, f32)> = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let start = g * group_size;
        let end = (start + group_size).min(n_experts);
        if start >= end {
            continue;
        }
        let mut vals: Vec<f32> = sel_scores[start..end].to_vec();
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let g_score = if bias.is_some() && vals.len() >= 2 {
            vals[0] + vals[1]
        } else {
            vals[0]
        };
        group_scores.push((g, g_score));
    }

    group_scores.sort_by(|(ga, sa), (gb, sb)| {
        sb.partial_cmp(sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ga.cmp(gb))
    });
    group_scores.truncate(topk_groups);

    let mut allowed = vec![false; n_experts];
    for (g, _) in group_scores {
        let start = g * group_size;
        let end = (start + group_size).min(n_experts);
        for flag in &mut allowed[start..end] {
            *flag = true;
        }
    }

    let mut candidates: Vec<(usize, f32, f32)> = (0..n_experts)
        .filter(|&i| allowed[i])
        .map(|i| (i, sel_scores[i], raw_scores[i]))
        .collect();
    candidates.sort_by(|(ia, sa, _), (ib, sb, _)| {
        sb.partial_cmp(sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    candidates.truncate(k);

    let chosen: Vec<(usize, f32)> = candidates.into_iter().map(|(i, _, w)| (i, w)).collect();
    finalize_weights(chosen, normalize, scaling_factor)
}

fn finalize_weights(
    chosen: Vec<(usize, f32)>,
    normalize: bool,
    scaling_factor: f32,
) -> (Vec<usize>, Vec<f32>) {
    let indices: Vec<usize> = chosen.iter().map(|(i, _)| *i).collect();
    let mut weights: Vec<f32> = chosen.iter().map(|(_, w)| *w).collect();

    if normalize {
        let sum: f32 = weights.iter().sum();
        if sum > 1e-20 {
            for w in &mut weights {
                *w /= sum;
            }
        }
    }
    if (scaling_factor - 1.0).abs() > 1e-7 {
        for w in &mut weights {
            *w *= scaling_factor;
        }
    }
    (indices, weights)
}
