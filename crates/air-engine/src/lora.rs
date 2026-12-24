use air_core::error::{AirError, Result};
use air_core::model::safetensors::SafeTensorModel;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AdapterId(pub String);

impl AdapterId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for AdapterId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl From<String> for AdapterId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Low-rank linear adaptation: `delta(x) = (x @ A @ B) * (alpha / rank)`.
///
/// Shapes:
/// - `x`: `[batch, in_dim]`
/// - `a`: `[in_dim, rank]` (row-major)
/// - `b`: `[rank, out_dim]` (row-major)
/// - output: `[batch, out_dim]`
#[derive(Debug, Clone)]
pub struct LoraLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraLinear {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self> {
        if rank == 0 || in_dim == 0 || out_dim == 0 {
            return Err(AirError::InvalidShape {
                expected: vec![in_dim.max(1), out_dim.max(1)],
                actual: vec![in_dim, out_dim, rank],
            });
        }
        if a.len() != in_dim * rank {
            return Err(AirError::InvalidShape {
                expected: vec![in_dim, rank],
                actual: vec![a.len()],
            });
        }
        if b.len() != rank * out_dim {
            return Err(AirError::InvalidShape {
                expected: vec![rank, out_dim],
                actual: vec![b.len()],
            });
        }
        Ok(Self {
            in_dim,
            out_dim,
            rank,
            alpha,
            a,
            b,
        })
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Computes batched `x @ A @ B * (alpha / rank)` for `batch_size` rows of `x`.
    pub fn forward_delta(&self, x: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        if x.len() != batch_size * self.in_dim {
            return Err(AirError::InvalidShape {
                expected: vec![batch_size, self.in_dim],
                actual: vec![x.len()],
            });
        }

        let mut out = vec![0.0_f32; batch_size * self.out_dim];
        let mut hidden = vec![0.0_f32; self.rank];
        let scale = self.scale();

        for row in 0..batch_size {
            let x_row = &x[row * self.in_dim..(row + 1) * self.in_dim];
            hidden.fill(0.0);

            for (k, &xv) in x_row.iter().enumerate() {
                let a_row = &self.a[k * self.rank..(k + 1) * self.rank];
                for (dst, &av) in hidden.iter_mut().zip(a_row.iter()) {
                    *dst += xv * av;
                }
            }

            let out_row = &mut out[row * self.out_dim..(row + 1) * self.out_dim];
            for (r, &hv) in hidden.iter().enumerate() {
                let hr = hv * scale;
                let b_row = &self.b[r * self.out_dim..(r + 1) * self.out_dim];
                for (dst, &bv) in out_row.iter_mut().zip(b_row.iter()) {
                    *dst += hr * bv;
                }
            }
        }

        Ok(out)
    }

    /// Adds `x @ A @ B * (alpha / rank)` directly onto `out`.
    pub fn apply_in_place(&self, x: &[f32], out: &mut [f32], batch_size: usize) -> Result<()> {
        if out.len() != batch_size * self.out_dim {
            return Err(AirError::InvalidShape {
                expected: vec![batch_size, self.out_dim],
                actual: vec![out.len()],
            });
        }
        let delta = self.forward_delta(x, batch_size)?;
        for (dst, d) in out.iter_mut().zip(delta.iter()) {
            *dst += d;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub id: AdapterId,
    pub rank: usize,
    pub alpha: f32,
    pub modules: HashMap<String, LoraLinear>,
}

impl LoraAdapter {
    pub fn new(id: impl Into<AdapterId>, rank: usize, alpha: f32) -> Self {
        Self {
            id: id.into(),
            rank,
            alpha,
            modules: HashMap::new(),
        }
    }

    pub fn add_module(&mut self, module_name: impl Into<String>, linear: LoraLinear) {
        self.modules.insert(module_name.into(), linear);
    }

    pub fn get_module(&self, module_name: &str) -> Option<&LoraLinear> {
        self.modules.get(module_name)
    }

    /// Loads PEFT-style LoRA weights (`*.lora_A.weight` `[rank, in_dim]` and
    /// `*.lora_B.weight` `[out_dim, rank]`) from a `SafeTensorModel`.
    pub fn from_safetensors(
        id: impl Into<AdapterId>,
        alpha: f32,
        model: &SafeTensorModel,
    ) -> Result<Self> {
        let mut a_tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut b_tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();

        for info in &model.tensors {
            if let Some(prefix) = info.name.strip_suffix(".lora_A.weight") {
                a_tensors.insert(
                    prefix.to_string(),
                    (info.shape.clone(), info.read_f32_vec()?),
                );
            } else if let Some(prefix) = info.name.strip_suffix(".lora_B.weight") {
                b_tensors.insert(
                    prefix.to_string(),
                    (info.shape.clone(), info.read_f32_vec()?),
                );
            }
        }

        let mut inferred_rank = 0usize;
        let mut modules = HashMap::new();
        for (prefix, (a_shape, a_raw)) in a_tensors {
            let Some((b_shape, b_raw)) = b_tensors.remove(&prefix) else {
                continue;
            };
            if a_shape.len() != 2 || b_shape.len() != 2 {
                return Err(AirError::InvalidShape {
                    expected: vec![2],
                    actual: vec![a_shape.len(), b_shape.len()],
                });
            }
            let rank = a_shape[0];
            let in_dim = a_shape[1];
            let out_dim = b_shape[0];
            if b_shape[1] != rank {
                return Err(AirError::InvalidShape {
                    expected: vec![out_dim, rank],
                    actual: b_shape,
                });
            }
            inferred_rank = inferred_rank.max(rank);
            let a_t = transpose_2d(&a_raw, rank, in_dim);
            let b_t = transpose_2d(&b_raw, out_dim, rank);
            let linear = LoraLinear::new(in_dim, out_dim, rank, alpha, a_t, b_t)?;
            let clean_name = prefix
                .strip_prefix("base_model.model.")
                .unwrap_or(&prefix)
                .to_string();
            modules.insert(clean_name, linear);
        }

        Ok(Self {
            id: id.into(),
            rank: inferred_rank.max(1),
            alpha,
            modules,
        })
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

pub struct AdapterCache {
    max_adapters: usize,
    adapters: HashMap<AdapterId, LoraAdapter>,
    lru_order: VecDeque<AdapterId>,
}

impl AdapterCache {
    pub fn new(max_adapters: usize) -> Self {
        Self {
            max_adapters: max_adapters.max(1),
            adapters: HashMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    pub fn insert(&mut self, adapter: LoraAdapter) {
        let id = adapter.id.clone();
        if self.adapters.contains_key(&id) {
            self.adapters.insert(id.clone(), adapter);
            self.touch(&id);
            return;
        }
        while self.adapters.len() >= self.max_adapters {
            if let Some(evicted) = self.lru_order.pop_front() {
                self.adapters.remove(&evicted);
            } else {
                break;
            }
        }
        self.adapters.insert(id.clone(), adapter);
        self.lru_order.push_back(id);
    }

    pub fn get(&mut self, id: &AdapterId) -> Option<&LoraAdapter> {
        if self.adapters.contains_key(id) {
            self.touch(id);
            self.adapters.get(id)
        } else {
            None
        }
    }

    pub fn peek(&self, id: &AdapterId) -> Option<&LoraAdapter> {
        self.adapters.get(id)
    }

    pub fn remove(&mut self, id: &AdapterId) -> Option<LoraAdapter> {
        self.lru_order.retain(|x| x != id);
        self.adapters.remove(id)
    }

    pub fn contains(&self, id: &AdapterId) -> bool {
        self.adapters.contains_key(id)
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    fn touch(&mut self, id: &AdapterId) {
        self.lru_order.retain(|x| x != id);
        self.lru_order.push_back(id.clone());
    }
}

pub struct MultiLoraPool {
    cache: AdapterCache,
    active_adapter: Option<AdapterId>,
}

impl Default for MultiLoraPool {
    fn default() -> Self {
        Self::new(16)
    }
}

impl MultiLoraPool {
    pub fn new(max_adapters: usize) -> Self {
        Self {
            cache: AdapterCache::new(max_adapters),
            active_adapter: None,
        }
    }

    pub fn load_adapter(&mut self, adapter: LoraAdapter) {
        let id = adapter.id.clone();
        self.cache.insert(adapter);
        if self.active_adapter.is_none() {
            self.active_adapter = Some(id);
        }
    }

    pub fn unload_adapter(&mut self, id: &AdapterId) -> bool {
        if self.active_adapter.as_ref() == Some(id) {
            self.active_adapter = None;
        }
        self.cache.remove(id).is_some()
    }

    pub fn set_active(&mut self, id: Option<AdapterId>) -> Result<()> {
        if let Some(ref aid) = id {
            if !self.cache.contains(aid) {
                return Err(AirError::Engine(format!(
                    "LoRA adapter '{}' is not loaded",
                    aid.as_str()
                )));
            }
        }
        self.active_adapter = id;
        Ok(())
    }

    pub fn active_adapter_id(&self) -> Option<&AdapterId> {
        self.active_adapter.as_ref()
    }

    pub fn active_adapter(&self) -> Option<&LoraAdapter> {
        self.active_adapter
            .as_ref()
            .and_then(|id| self.cache.peek(id))
    }

    pub fn get_adapter(&mut self, id: &AdapterId) -> Option<&LoraAdapter> {
        self.cache.get(id)
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Groups batch element indices by adapter ID while preserving first-seen order.
    pub fn group_by_adapter(
        assignments: &[Option<AdapterId>],
    ) -> Vec<(Option<AdapterId>, Vec<usize>)> {
        let mut groups: Vec<(Option<AdapterId>, Vec<usize>)> = Vec::new();
        let mut index_map: HashMap<Option<AdapterId>, usize> = HashMap::new();
        for (row_idx, aid) in assignments.iter().enumerate() {
            if let Some(&pos) = index_map.get(aid) {
                groups[pos].1.push(row_idx);
            } else {
                let pos = groups.len();
                index_map.insert(aid.clone(), pos);
                groups.push((aid.clone(), vec![row_idx]));
            }
        }
        groups
    }

    /// Applies batched LoRA deltas `x @ A @ B * (alpha / rank)` across heterogeneous
    /// per-row adapter assignments for `module_name`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_batched_delta(
        &mut self,
        module_name: &str,
        x: &[f32],
        out: &mut [f32],
        batch_size: usize,
        in_dim: usize,
        out_dim: usize,
        assignments: &[Option<AdapterId>],
    ) -> Result<()> {
        if assignments.len() != batch_size {
            return Err(AirError::InvalidShape {
                expected: vec![batch_size],
                actual: vec![assignments.len()],
            });
        }
        if x.len() != batch_size * in_dim {
            return Err(AirError::InvalidShape {
                expected: vec![batch_size, in_dim],
                actual: vec![x.len()],
            });
        }
        if out.len() != batch_size * out_dim {
            return Err(AirError::InvalidShape {
                expected: vec![batch_size, out_dim],
                actual: vec![out.len()],
            });
        }

        let groups = Self::group_by_adapter(assignments);
        for (aid_opt, indices) in groups {
            let Some(aid) = aid_opt else {
                continue;
            };
            let Some(adapter) = self.cache.get(&aid) else {
                return Err(AirError::Engine(format!(
                    "LoRA adapter '{}' missing during batched forward",
                    aid.as_str()
                )));
            };
            let Some(lora_lin) = adapter.get_module(module_name) else {
                continue;
            };
            if lora_lin.in_dim != in_dim || lora_lin.out_dim != out_dim {
                return Err(AirError::InvalidShape {
                    expected: vec![in_dim, out_dim],
                    actual: vec![lora_lin.in_dim, lora_lin.out_dim],
                });
            }

            let group_bs = indices.len();
            let mut x_group = Vec::with_capacity(group_bs * in_dim);
            for &row in &indices {
                x_group.extend_from_slice(&x[row * in_dim..(row + 1) * in_dim]);
            }

            let delta = lora_lin.forward_delta(&x_group, group_bs)?;
            for (g_idx, &row) in indices.iter().enumerate() {
                let src = &delta[g_idx * out_dim..(g_idx + 1) * out_dim];
                let dst = &mut out[row * out_dim..(row + 1) * out_dim];
                for o in 0..out_dim {
                    dst[o] += src[o];
                }
            }
        }

        Ok(())
    }
}
