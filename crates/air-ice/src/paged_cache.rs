use air_core::arch::primitives::LoopSchedule;
use air_core::arch::Mixer;
use air_core::error::{AirError, Result};
use std::collections::HashMap;

pub const PAGE_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalBlockId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogicalBlockId(pub usize);

pub type BlockTable = Vec<PhysicalBlockId>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadCacheRole {
    /// Full uncompressed/paged KV cache for long-range factual retrieval heads (DuoAttention).
    Retrieval,
    /// Constant-size cache holding only attention sinks + recent sliding window (DuoAttention).
    Streaming {
        sink_tokens: usize,
        local_window: usize,
    },
}

pub struct PagedKvCache {
    block_size: usize,
    num_physical_blocks: usize,
    free_blocks: Vec<PhysicalBlockId>,
    ref_counts: Vec<usize>,
    block_tables: HashMap<usize, BlockTable>,
    layer_kinds: Vec<Mixer>,
    num_kv_shared_layers: usize,
    layer_tables: HashMap<usize, Vec<BlockTable>>,
    head_roles: Vec<HeadCacheRole>,
}

impl PagedKvCache {
    pub fn new(num_physical_blocks: usize) -> Self {
        // Reverse order so popping allocates block 0, 1, 2, ... deterministically.
        let free_blocks = (0..num_physical_blocks)
            .rev()
            .map(PhysicalBlockId)
            .collect();
        Self {
            block_size: PAGE_BLOCK_SIZE,
            num_physical_blocks,
            free_blocks,
            ref_counts: vec![0; num_physical_blocks],
            block_tables: HashMap::new(),
            layer_kinds: Vec::new(),
            num_kv_shared_layers: 0,
            layer_tables: HashMap::new(),
            head_roles: Vec::new(),
        }
    }

    /// Configures per-head DuoAttention cache roles (`Retrieval` full KV vs `Streaming` sink+local).
    pub fn set_head_roles(&mut self, roles: Vec<HeadCacheRole>) {
        self.head_roles = roles;
    }

    pub fn head_roles(&self) -> &[HeadCacheRole] {
        &self.head_roles
    }

    /// Returns total effective KV tokens retained across all configured heads at `seq_len`
    /// and the memory reduction ratio (`full_tokens / duo_tokens`).
    pub fn duo_kv_budget(&self, seq_len: usize) -> (usize, usize, f64) {
        if self.head_roles.is_empty() || seq_len == 0 {
            return (0, 0, 1.0);
        }
        let full = self.head_roles.len() * seq_len;
        let retained: usize = self
            .head_roles
            .iter()
            .map(|r| match *r {
                HeadCacheRole::Retrieval => seq_len,
                HeadCacheRole::Streaming {
                    sink_tokens,
                    local_window,
                } => seq_len.min(sink_tokens.saturating_add(local_window)),
            })
            .sum();
        let ratio = if retained > 0 {
            full as f64 / retained as f64
        } else {
            1.0
        };
        (full, retained, ratio)
    }

    pub fn with_layers(num_physical_blocks: usize, layer_kinds: Vec<Mixer>) -> Self {
        let mut cache = Self::new(num_physical_blocks);
        cache.layer_kinds = layer_kinds;
        cache
    }

    pub fn with_shared_tail(
        num_physical_blocks: usize,
        layer_kinds: Vec<Mixer>,
        num_kv_shared_layers: usize,
    ) -> Self {
        let mut cache = Self::with_layers(num_physical_blocks, layer_kinds);
        cache.num_kv_shared_layers = num_kv_shared_layers;
        cache
    }

    pub fn with_loop_schedule(
        num_physical_blocks: usize,
        layer_kinds: &[Mixer],
        loop_schedule: Option<LoopSchedule>,
        num_kv_shared_layers: usize,
    ) -> Self {
        let expanded = match loop_schedule {
            Some(ls) => {
                let n = layer_kinds.len();
                let core_start = ls.core_start.min(n);
                let core_end = ls.core_end.min(n).max(core_start);
                let num_passes = ls.num_passes.max(1);
                let mut out = Vec::with_capacity(
                    core_start + num_passes * (core_end - core_start) + (n - core_end),
                );
                out.extend_from_slice(&layer_kinds[..core_start]);
                for _ in 0..num_passes {
                    out.extend_from_slice(&layer_kinds[core_start..core_end]);
                }
                out.extend_from_slice(&layer_kinds[core_end..]);
                out
            }
            None => layer_kinds.to_vec(),
        };
        Self::with_shared_tail(num_physical_blocks, expanded, num_kv_shared_layers)
    }

    #[inline]
    pub fn is_recurrent_mixer(mixer: Mixer) -> bool {
        matches!(
            mixer,
            Mixer::GatedDeltaNet { .. }
                | Mixer::Mamba2 { .. }
                | Mixer::LightningAttn { .. }
                | Mixer::ShortConv { .. }
        )
    }

    #[inline]
    pub fn is_kv_layer(&self, layer: usize) -> bool {
        let shared_start = self
            .layer_kinds
            .len()
            .saturating_sub(self.num_kv_shared_layers);
        layer < shared_start
            && self
                .layer_kinds
                .get(layer)
                .is_some_and(|&m| !Self::is_recurrent_mixer(m))
    }

    fn pop_free_block(&mut self) -> Result<PhysicalBlockId> {
        let block = self
            .free_blocks
            .pop()
            .ok_or_else(|| AirError::Ice("Out of physical KV cache blocks".into()))?;
        self.ref_counts[block.0] = 1;
        Ok(block)
    }

    pub fn allocate_block(&mut self, seq_id: usize) -> Result<PhysicalBlockId> {
        let block = self.pop_free_block()?;
        self.block_tables.entry(seq_id).or_default().push(block);
        Ok(block)
    }

    /// Allocate one KV cache block for `(seq_id, layer)`.
    /// Recurrent/conv layers (`GatedDeltaNet`, `Mamba2`, `LightningAttn`, `ShortConv`)
    /// and KV-shared tail layers allocate 0 VRAM blocks and return `Ok(None)`.
    pub fn allocate_layer_block(
        &mut self,
        seq_id: usize,
        layer: usize,
    ) -> Result<Option<PhysicalBlockId>> {
        if layer >= self.layer_kinds.len() {
            return Err(AirError::Ice(format!(
                "Layer index {layer} out of range (num_layers={})",
                self.layer_kinds.len()
            )));
        }

        let num_layers = self.layer_kinds.len();
        if !self.is_kv_layer(layer) {
            self.layer_tables
                .entry(seq_id)
                .or_insert_with(|| vec![Vec::new(); num_layers]);
            return Ok(None);
        }

        let block = self.pop_free_block()?;
        let tables = self
            .layer_tables
            .entry(seq_id)
            .or_insert_with(|| vec![Vec::new(); num_layers]);
        tables[layer].push(block);
        Ok(Some(block))
    }

    /// Return the block table for `(seq_id, layer)`.
    /// Returns `None` for recurrent/conv layers, KV-shared tail layers,
    /// unknown sequence IDs, or out-of-range layer indices.
    pub fn blocks_for_layer(&self, seq_id: usize, layer: usize) -> Option<&BlockTable> {
        if self.layer_kinds.is_empty() {
            return if layer == 0 {
                self.block_tables.get(&seq_id)
            } else {
                None
            };
        }
        if !self.is_kv_layer(layer) {
            return None;
        }
        self.layer_tables
            .get(&seq_id)
            .and_then(|tables| tables.get(layer))
    }

    pub fn free_sequence(&mut self, seq_id: usize) {
        if let Some(blocks) = self.block_tables.remove(&seq_id) {
            for block in blocks {
                let _ = self.dec_ref(block);
            }
        }
        if let Some(layers) = self.layer_tables.remove(&seq_id) {
            for blocks in layers {
                for block in blocks {
                    let _ = self.dec_ref(block);
                }
            }
        }
    }

    pub fn get_block_table(&self, seq_id: usize) -> Option<&Vec<PhysicalBlockId>> {
        self.block_tables.get(&seq_id)
    }

    pub fn inc_ref(&mut self, block: PhysicalBlockId) -> Result<usize> {
        let rc = self
            .ref_counts
            .get_mut(block.0)
            .ok_or_else(|| AirError::Ice(format!("Invalid PhysicalBlockId({})", block.0)))?;
        *rc += 1;
        Ok(*rc)
    }

    pub fn dec_ref(&mut self, block: PhysicalBlockId) -> Result<usize> {
        let rc = self
            .ref_counts
            .get_mut(block.0)
            .ok_or_else(|| AirError::Ice(format!("Invalid PhysicalBlockId({})", block.0)))?;
        if *rc == 0 {
            return Err(AirError::Ice(format!(
                "Double free on PhysicalBlockId({})",
                block.0
            )));
        }
        *rc -= 1;
        let remaining = *rc;
        if remaining == 0 {
            self.free_blocks.push(block);
        }
        Ok(remaining)
    }

    pub fn ref_count(&self, block: PhysicalBlockId) -> usize {
        self.ref_counts.get(block.0).copied().unwrap_or(0)
    }

    /// Attach existing prefix blocks to `seq_id`, incrementing each block's refcount for COW sharing.
    pub fn share_prefix_blocks(&mut self, seq_id: usize, blocks: &[PhysicalBlockId]) -> Result<()> {
        for &b in blocks {
            self.inc_ref(b)?;
        }
        self.block_tables
            .entry(seq_id)
            .or_default()
            .extend_from_slice(blocks);
        Ok(())
    }

    /// Attach existing prefix blocks to `(seq_id, layer)` with refcount increment.
    pub fn share_layer_prefix_blocks(
        &mut self,
        seq_id: usize,
        layer: usize,
        blocks: &[PhysicalBlockId],
    ) -> Result<()> {
        if !self.is_kv_layer(layer) {
            return Err(AirError::Ice(format!(
                "Layer {layer} does not use a KV block table"
            )));
        }
        for &b in blocks {
            self.inc_ref(b)?;
        }
        let num_layers = self.layer_kinds.len();
        let tables = self
            .layer_tables
            .entry(seq_id)
            .or_insert_with(|| vec![Vec::new(); num_layers]);
        tables[layer].extend_from_slice(blocks);
        Ok(())
    }

    /// Perform Copy-on-Write if `block_idx` in `seq_id`'s block table has `ref_count > 1`.
    pub fn cow_block(&mut self, seq_id: usize, block_idx: usize) -> Result<PhysicalBlockId> {
        let current = *self
            .block_tables
            .get(&seq_id)
            .and_then(|t| t.get(block_idx))
            .ok_or_else(|| AirError::Ice("Block index out of range for COW".into()))?;

        if self.ref_count(current) <= 1 {
            return Ok(current);
        }

        let fresh = self.pop_free_block()?;
        self.dec_ref(current)?;
        if let Some(table) = self.block_tables.get_mut(&seq_id) {
            table[block_idx] = fresh;
        }
        Ok(fresh)
    }

    /// Perform Copy-on-Write for `(seq_id, layer, block_idx)`.
    pub fn cow_layer_block(
        &mut self,
        seq_id: usize,
        layer: usize,
        block_idx: usize,
    ) -> Result<PhysicalBlockId> {
        let current = *self
            .layer_tables
            .get(&seq_id)
            .and_then(|layers| layers.get(layer))
            .and_then(|t| t.get(block_idx))
            .ok_or_else(|| AirError::Ice("Layer block index out of range for COW".into()))?;

        if self.ref_count(current) <= 1 {
            return Ok(current);
        }

        let fresh = self.pop_free_block()?;
        self.dec_ref(current)?;
        if let Some(layers) = self.layer_tables.get_mut(&seq_id) {
            layers[layer][block_idx] = fresh;
        }
        Ok(fresh)
    }

    /// Remove a specific physical block from a sequence's table (e.g., after NVMe spill)
    /// and decrement its refcount.
    pub fn evict_block_from_sequence(
        &mut self,
        seq_id: usize,
        block: PhysicalBlockId,
    ) -> Result<bool> {
        let mut removed = false;
        if let Some(table) = self.block_tables.get_mut(&seq_id) {
            if let Some(pos) = table.iter().position(|&b| b == block) {
                table.remove(pos);
                removed = true;
            }
        }
        if !removed {
            if let Some(layers) = self.layer_tables.get_mut(&seq_id) {
                for table in layers.iter_mut() {
                    if let Some(pos) = table.iter().position(|&b| b == block) {
                        table.remove(pos);
                        removed = true;
                        break;
                    }
                }
            }
        }
        if removed {
            self.dec_ref(block)?;
        }
        Ok(removed)
    }

    pub fn free_block_count(&self) -> usize {
        self.free_blocks.len()
    }

    pub fn total_block_count(&self) -> usize {
        self.num_physical_blocks
    }

    pub fn used_block_count(&self) -> usize {
        self.num_physical_blocks
            .saturating_sub(self.free_blocks.len())
    }

    pub fn utilization(&self) -> f32 {
        if self.num_physical_blocks == 0 {
            0.0
        } else {
            self.used_block_count() as f32 / self.num_physical_blocks as f32
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_layers(&self) -> usize {
        self.layer_kinds.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_short_conv_and_shared_tail_allocate_zero_kv_blocks() {
        let layers = vec![
            Mixer::ShortConv { kernel: 3 },
            Mixer::SlidingWindow { window: 64 },
            Mixer::Sdpa,
            Mixer::SlidingWindow { window: 64 },
            Mixer::Sdpa,
        ];
        let mut cache = PagedKvCache::with_shared_tail(8, layers, 2);
        assert!(PagedKvCache::is_recurrent_mixer(Mixer::ShortConv {
            kernel: 3
        }));
        assert!(!cache.is_kv_layer(0));
        assert!(cache.is_kv_layer(1));
        assert!(cache.is_kv_layer(2));
        assert!(!cache.is_kv_layer(3));
        assert!(!cache.is_kv_layer(4));

        for l in 0..5 {
            let res = cache.allocate_layer_block(1, l).unwrap();
            assert_eq!(res.is_some(), l == 1 || l == 2);
        }
        assert_eq!(cache.used_block_count(), 2);
        assert!(cache.blocks_for_layer(1, 0).is_none());
        assert!(cache.blocks_for_layer(1, 3).is_none());
        assert!(cache.share_layer_prefix_blocks(2, 3, &[]).is_err());

        cache.free_sequence(1);
        assert_eq!(cache.used_block_count(), 0);
    }

    #[test]
    fn test_loop_schedule_expands_independent_kv_slots() {
        let layers = [
            Mixer::SlidingWindow { window: 32 },
            Mixer::Sdpa,
            Mixer::ShortConv { kernel: 3 },
            Mixer::Sdpa,
        ];
        let ls = LoopSchedule {
            core_start: 1,
            core_end: 3,
            num_passes: 3,
            gate_rank: 4,
            is_varloop: true,
        };
        // Expanded: [0, (1, 2) x 3, 3] => 8 logical layers:
        // [SWA, Sdpa, ShortConv, Sdpa, ShortConv, Sdpa, ShortConv, Sdpa]
        let mut cache = PagedKvCache::with_loop_schedule(16, &layers, Some(ls), 1);
        assert_eq!(cache.num_layers(), 8);

        let expected_kv = [true, true, false, true, false, true, false, false];
        for (l, &want_kv) in expected_kv.iter().enumerate() {
            assert_eq!(cache.is_kv_layer(l), want_kv, "layer {l}");
            assert_eq!(cache.allocate_layer_block(9, l).unwrap().is_some(), want_kv);
        }
        assert_eq!(cache.used_block_count(), 4);
        assert_ne!(
            cache.blocks_for_layer(9, 1).unwrap()[0],
            cache.blocks_for_layer(9, 3).unwrap()[0]
        );
        assert_ne!(
            cache.blocks_for_layer(9, 3).unwrap()[0],
            cache.blocks_for_layer(9, 5).unwrap()[0]
        );
    }
}
