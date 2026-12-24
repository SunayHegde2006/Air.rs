//! Zero-copy memory-mapped (`mmap`) packed weight storage and fused tile-by-tile matvec.
//!
//! Keeps model weights in their compact quantized/half representation (`Q4_0`, `Q8_0`,
//! `F16`, `BF16`, `F32`) instead of expanding every tensor to `Vec<f32>` in host RAM,
//! and decodes tiny chunks into L1 scratch while multiplying with `dot_f32_fast`.

use crate::error::{AirError, Result};
use crate::model::gguf_parser::{dequantize_q4_0_nibble_block, dequantize_q8_0_blocks};
use crate::ops::forward::dot_f32_fast;
use crate::types::DType;
use half::{bf16, f16};
use std::collections::HashMap;
use std::path::Path;

/// Read-only memory-mapped file on Unix (`libc::mmap`), with a safe `std::fs::read` fallback.
pub struct MappedFile {
    #[cfg(unix)]
    ptr: *mut libc::c_void,
    len: usize,
    #[cfg(not(unix))]
    bytes: Vec<u8>,
}

#[cfg(unix)]
unsafe impl Send for MappedFile {}
#[cfg(unix)]
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = std::fs::File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Self {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                });
            }
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(AirError::Io(std::io::Error::last_os_error()));
            }
            Ok(Self { ptr, len })
        }
        #[cfg(not(unix))]
        {
            let bytes = std::fs::read(path)?;
            let len = bytes.len();
            Ok(Self { len, bytes })
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        #[cfg(unix)]
        {
            if self.len == 0 || self.ptr.is_null() {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
            }
        }
        #[cfg(not(unix))]
        {
            &self.bytes
        }
    }
}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

/// Sentinel shard index for bytes stored in `PackedWeightStore::owned` (never aliases mmap shard 0).
pub const OWNED_SHARD_IDX: usize = usize::MAX;

/// Compact tensor descriptor pointing into either a `MappedFile` or owned packed byte buffer.
#[derive(Debug, Clone)]
pub struct PackedTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub byte_len: usize,
    /// Shard index for multi-file `mmap` stores (`0..` for mapped shards, `OWNED_SHARD_IDX` for `owned`).
    pub shard_idx: usize,
}

/// Optional per-tensor block dequantizer callback (e.g. `air_uqe::dequantize_gguf_tensor`)
/// so exotic block quant formats (`Q4_K`, `IQ*`, `PTQ1_0`, `MXFP4`, etc.) never require
/// eagerly expanding the entire model into `f32` host RAM.
pub type DequantFn = fn(DType, &[u8], usize) -> Result<Vec<f32>>;

/// Holds weights in packed format (zero `f32` expansion!) backed by one or more `MappedFile` shards or RAM bytes.
pub struct PackedWeightStore {
    mapped: Option<MappedFile>,
    extra_maps: Vec<MappedFile>,
    owned: Vec<u8>,
    tensors: HashMap<String, PackedTensor>,
}

impl std::fmt::Debug for PackedWeightStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedWeightStore")
            .field("tensors", &self.tensors.len())
            .field("packed_bytes", &self.packed_bytes())
            .field("mmap", &self.mapped.is_some())
            .field(
                "shards",
                &(usize::from(self.mapped.is_some()) + self.extra_maps.len()),
            )
            .finish()
    }
}

impl Default for PackedWeightStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PackedWeightStore {
    pub fn new() -> Self {
        Self {
            mapped: None,
            extra_maps: Vec::new(),
            owned: Vec::new(),
            tensors: HashMap::new(),
        }
    }

    pub fn from_mapped(mapped: MappedFile) -> Self {
        Self {
            mapped: Some(mapped),
            extra_maps: Vec::new(),
            owned: Vec::new(),
            tensors: HashMap::new(),
        }
    }

    /// Adds a memory-mapped shard file (used for single/multi-shard SafeTensors) and returns its `shard_idx`.
    pub fn add_mapped_shard(&mut self, mapped: MappedFile) -> usize {
        if self.mapped.is_none() {
            self.mapped = Some(mapped);
            0
        } else {
            self.extra_maps.push(mapped);
            self.extra_maps.len()
        }
    }

    pub fn insert_owned(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        raw: &[u8],
    ) {
        let offset = self.owned.len();
        self.owned.extend_from_slice(raw);
        self.tensors.insert(
            name.into(),
            PackedTensor {
                dtype,
                shape,
                offset,
                byte_len: raw.len(),
                shard_idx: OWNED_SHARD_IDX,
            },
        );
    }

    pub fn register_mapped_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        offset: usize,
        byte_len: usize,
    ) -> Result<()> {
        self.register_shard_tensor(name, 0, dtype, shape, offset, byte_len)
    }

    pub fn register_shard_tensor(
        &mut self,
        name: impl Into<String>,
        shard_idx: usize,
        dtype: DType,
        shape: Vec<usize>,
        offset: usize,
        byte_len: usize,
    ) -> Result<()> {
        let backing_len = self.shard_len(shard_idx).ok_or_else(|| {
            AirError::Config(format!(
                "PackedWeightStore shard {shard_idx} does not exist"
            ))
        })?;
        let end = offset
            .checked_add(byte_len)
            .filter(|&e| e <= backing_len)
            .ok_or_else(|| AirError::InvalidShape {
                expected: vec![end_hint(offset, byte_len)],
                actual: vec![backing_len],
            })?;
        let _ = end;
        self.tensors.insert(
            name.into(),
            PackedTensor {
                dtype,
                shape,
                offset,
                byte_len,
                shard_idx,
            },
        );
        Ok(())
    }

    fn shard_len(&self, shard_idx: usize) -> Option<usize> {
        if shard_idx == OWNED_SHARD_IDX {
            Some(self.owned.len())
        } else if shard_idx == 0 {
            self.mapped.as_ref().map(MappedFile::len)
        } else {
            self.extra_maps.get(shard_idx - 1).map(MappedFile::len)
        }
    }

    pub fn get_meta(&self, name: &str) -> Option<&PackedTensor> {
        self.tensors.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn raw_bytes(&self, name: &str) -> Option<(&PackedTensor, &[u8])> {
        let meta = self.tensors.get(name)?;
        let src = if meta.shard_idx == OWNED_SHARD_IDX {
            &self.owned
        } else if meta.shard_idx == 0 {
            self.mapped.as_ref()?.as_slice()
        } else {
            self.extra_maps.get(meta.shard_idx - 1)?.as_slice()
        };
        let end = meta.offset.checked_add(meta.byte_len)?;
        Some((meta, src.get(meta.offset..end)?))
    }

    /// Total packed byte footprint across all registered tensors (vs `4 * elements` for `f32`).
    pub fn packed_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.byte_len).sum()
    }

    /// Equivalent `f32` RAM footprint if eagerly dequantized on load.
    pub fn equivalent_f32_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|t| t.shape.iter().product::<usize>() * 4)
            .sum()
    }

    pub fn compression_ratio_vs_f32(&self) -> f64 {
        let p = self.packed_bytes();
        if p == 0 {
            1.0
        } else {
            self.equivalent_f32_bytes() as f64 / p as f64
        }
    }

    /// Decodes a single tensor into `Vec<f32>` on demand (never expands the whole model).
    pub fn dequantize_tensor_f32(
        &self,
        name: &str,
        dequant_opt: Option<DequantFn>,
    ) -> Result<Vec<f32>> {
        let (meta, bytes) = self
            .raw_bytes(name)
            .ok_or_else(|| AirError::Config(format!("Packed tensor '{name}' not found")))?;
        let n_elems: usize = meta.shape.iter().product();
        match meta.dtype {
            DType::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            DType::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect()),
            DType::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect()),
            DType::Q4_0 => {
                let mut out = vec![0.0f32; n_elems];
                for (blk, dst) in bytes
                    .as_chunks::<18>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<32>().0.iter_mut())
                {
                    let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    dequantize_q4_0_nibble_block(&blk[2..18], scale, dst);
                }
                Ok(out)
            }
            DType::Q8_0 => {
                let mut out = vec![0.0f32; n_elems];
                dequantize_q8_0_blocks(bytes, &mut out);
                Ok(out)
            }
            other => {
                let dq = dequant_opt.ok_or_else(|| {
                    AirError::Quantization(format!(
                        "No dequantizer registered for packed tensor '{name}' ({other:?})"
                    ))
                })?;
                dq(other, bytes, n_elems)
            }
        }
    }

    /// O(1) single-row lookup straight from `mmap` for token embeddings (avoids materializing `[vocab, hidden]`).
    pub fn row_f32_with(
        &self,
        name: &str,
        row: usize,
        dequant_opt: Option<DequantFn>,
    ) -> Result<Vec<f32>> {
        let (meta, bytes) = self
            .raw_bytes(name)
            .ok_or_else(|| AirError::Config(format!("Packed tensor '{name}' not found")))?;
        if meta.shape.len() != 2 || row >= meta.shape[0] {
            return Err(AirError::InvalidShape {
                expected: vec![meta.shape.first().copied().unwrap_or(0)],
                actual: vec![row],
            });
        }
        let in_dim = meta.shape[1];
        let mut out = vec![0.0f32; in_dim];
        match meta.dtype {
            DType::F32 => {
                let rb = in_dim * 4;
                let s = &bytes[row * rb..(row + 1) * rb];
                for (d, c) in out.iter_mut().zip(s.as_chunks::<4>().0.iter()) {
                    *d = f32::from_le_bytes(*c);
                }
            }
            DType::F16 => {
                let rb = in_dim * 2;
                let s = &bytes[row * rb..(row + 1) * rb];
                for (d, c) in out.iter_mut().zip(s.as_chunks::<2>().0.iter()) {
                    *d = f16::from_le_bytes(*c).to_f32();
                }
            }
            DType::BF16 => {
                let rb = in_dim * 2;
                let s = &bytes[row * rb..(row + 1) * rb];
                for (d, c) in out.iter_mut().zip(s.as_chunks::<2>().0.iter()) {
                    *d = bf16::from_le_bytes(*c).to_f32();
                }
            }
            DType::Q4_0 if in_dim.is_multiple_of(32) => {
                let bpr = in_dim / 32;
                let rb = bpr * 18;
                let s = &bytes[row * rb..(row + 1) * rb];
                for b in 0..bpr {
                    let blk = &s[b * 18..(b + 1) * 18];
                    let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    dequantize_q4_0_nibble_block(
                        &blk[2..18],
                        scale,
                        &mut out[b * 32..(b + 1) * 32],
                    );
                }
            }
            DType::Q8_0 if in_dim.is_multiple_of(32) => {
                let bpr = in_dim / 32;
                let rb = bpr * 34;
                let s = &bytes[row * rb..(row + 1) * rb];
                dequantize_q8_0_blocks(s, &mut out);
            }
            _ => {
                let full = self.dequantize_tensor_f32(name, dequant_opt)?;
                out.copy_from_slice(&full[row * in_dim..(row + 1) * in_dim]);
            }
        }
        Ok(out)
    }

    /// Computes `out = W @ x` directly from packed bytes using stack/L1 tile decoding + `dot_f32_fast`.
    pub fn matvec_f32(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.matvec_f32_with(name, x, None)
    }

    /// Same as `matvec_f32`, plus optional per-tensor dequantizer callback for all 6 quant families.
    pub fn matvec_f32_with(
        &self,
        name: &str,
        x: &[f32],
        dequant_opt: Option<DequantFn>,
    ) -> Result<Vec<f32>> {
        let (meta, bytes) = self
            .raw_bytes(name)
            .ok_or_else(|| AirError::Config(format!("Packed tensor '{name}' not found")))?;
        if meta.shape.len() != 2 {
            return Err(AirError::InvalidShape {
                expected: vec![0, x.len()],
                actual: meta.shape.clone(),
            });
        }
        let out_dim = meta.shape[0];
        let in_dim = meta.shape[1];
        if x.len() != in_dim {
            return Err(AirError::InvalidShape {
                expected: vec![in_dim],
                actual: vec![x.len()],
            });
        }

        let mut out = vec![0.0f32; out_dim];
        // Data-driven ST/MT crossover measured on AMD Ryzen 5 7600 (6C/12T):
        // Q4_0/F16 beat 1T at >=4M MACs (2.5-5.4x speedup); Q8_0/BF16/F32 at >=8M MACs (1.5-3.7x).
        // Below those thresholds 1T avoids ~260-480us std::thread::scope spawn overhead.
        let macs = out_dim.saturating_mul(in_dim);
        let mt_threshold = match meta.dtype {
            DType::Q4_0 | DType::F16 => 4_194_304,
            _ => 8_388_608,
        };
        let n_threads = if macs >= mt_threshold {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(out_dim.max(1))
        } else {
            1
        };

        fn shard_rows<F>(out: &mut [f32], n_threads: usize, f: F)
        where
            F: Fn(usize, &mut [f32]) + Sync,
        {
            if n_threads <= 1 {
                f(0, out);
            } else {
                let chunk = out.len().div_ceil(n_threads);
                std::thread::scope(|scope| {
                    for (t_idx, o_chunk) in out.chunks_mut(chunk).enumerate() {
                        let o_start = t_idx * chunk;
                        let f_ref = &f;
                        scope.spawn(move || f_ref(o_start, o_chunk));
                    }
                });
            }
        }

        let check_bytes = |row_bytes: usize| -> Result<()> {
            let need = out_dim
                .checked_mul(row_bytes)
                .ok_or_else(|| AirError::InvalidShape {
                    expected: vec![usize::MAX],
                    actual: vec![bytes.len()],
                })?;
            if bytes.len() < need {
                return Err(AirError::InvalidShape {
                    expected: vec![need],
                    actual: vec![bytes.len()],
                });
            }
            Ok(())
        };

        match meta.dtype {
            DType::F32 => {
                let row_bytes = in_dim
                    .checked_mul(4)
                    .ok_or_else(|| AirError::InvalidShape {
                        expected: vec![usize::MAX],
                        actual: vec![bytes.len()],
                    })?;
                check_bytes(row_bytes)?;
                shard_rows(&mut out, n_threads, |o_start, o_chunk| {
                    let mut scratch = vec![0.0f32; in_dim];
                    for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let row = &bytes[o * row_bytes..(o + 1) * row_bytes];
                        for (s, c) in scratch.iter_mut().zip(row.as_chunks::<4>().0.iter()) {
                            *s = f32::from_le_bytes(*c);
                        }
                        *dst = dot_f32_fast(x, &scratch);
                    }
                });
            }
            DType::F16 => {
                let row_bytes = in_dim
                    .checked_mul(2)
                    .ok_or_else(|| AirError::InvalidShape {
                        expected: vec![usize::MAX],
                        actual: vec![bytes.len()],
                    })?;
                check_bytes(row_bytes)?;
                shard_rows(&mut out, n_threads, |o_start, o_chunk| {
                    let mut scratch = vec![0.0f32; in_dim];
                    for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let row = &bytes[o * row_bytes..(o + 1) * row_bytes];
                        for (s, c) in scratch.iter_mut().zip(row.as_chunks::<2>().0.iter()) {
                            *s = f16::from_le_bytes(*c).to_f32();
                        }
                        *dst = dot_f32_fast(x, &scratch);
                    }
                });
            }
            DType::BF16 => {
                let row_bytes = in_dim
                    .checked_mul(2)
                    .ok_or_else(|| AirError::InvalidShape {
                        expected: vec![usize::MAX],
                        actual: vec![bytes.len()],
                    })?;
                check_bytes(row_bytes)?;
                shard_rows(&mut out, n_threads, |o_start, o_chunk| {
                    let mut scratch = vec![0.0f32; in_dim];
                    for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let row = &bytes[o * row_bytes..(o + 1) * row_bytes];
                        for (s, c) in scratch.iter_mut().zip(row.as_chunks::<2>().0.iter()) {
                            *s = bf16::from_le_bytes(*c).to_f32();
                        }
                        *dst = dot_f32_fast(x, &scratch);
                    }
                });
            }
            DType::Q4_0 => {
                if !in_dim.is_multiple_of(32) {
                    return Err(AirError::Quantization(
                        "Q4_0 row width must be a multiple of 32".into(),
                    ));
                }
                let blocks_per_row = in_dim / 32;
                let row_bytes = blocks_per_row * 18;
                check_bytes(row_bytes)?;
                shard_rows(&mut out, n_threads, |o_start, o_chunk| {
                    let mut block_buf = [0.0f32; 32];
                    for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let row = &bytes[o * row_bytes..(o + 1) * row_bytes];
                        let mut sum = 0.0f32;
                        for b in 0..blocks_per_row {
                            let blk = &row[b * 18..(b + 1) * 18];
                            let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                            dequantize_q4_0_nibble_block(&blk[2..18], scale, &mut block_buf);
                            sum += dot_f32_fast(&x[b * 32..(b + 1) * 32], &block_buf);
                        }
                        *dst = sum;
                    }
                });
            }
            DType::Q8_0 => {
                if !in_dim.is_multiple_of(32) {
                    return Err(AirError::Quantization(
                        "Q8_0 row width must be a multiple of 32".into(),
                    ));
                }
                let blocks_per_row = in_dim / 32;
                let row_bytes = blocks_per_row * 34;
                check_bytes(row_bytes)?;
                shard_rows(&mut out, n_threads, |o_start, o_chunk| {
                    let mut row_f32 = vec![0.0f32; in_dim];
                    for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let row = &bytes[o * row_bytes..(o + 1) * row_bytes];
                        dequantize_q8_0_blocks(row, &mut row_f32);
                        *dst = dot_f32_fast(x, &row_f32);
                    }
                });
            }
            other => {
                let dq = dequant_opt.ok_or_else(|| {
                    AirError::Quantization(format!(
                        "No dequantizer registered for packed matvec dtype {other:?}"
                    ))
                })?;
                // Stream one row at a time whenever block stride divides evenly by `out_dim`
                // (avoids allocating `out_dim * in_dim * 4` bytes on Q4_K / IQ* / PTQ1_0 / etc.).
                let row_probe = (out_dim > 0 && bytes.len().is_multiple_of(out_dim))
                    .then(|| bytes.len() / out_dim)
                    .filter(|&rb| rb > 0)
                    .and_then(|rb| {
                        let r0 = dq(other, &bytes[..rb], in_dim).ok()?;
                        (r0.len() >= in_dim).then_some((rb, r0))
                    });
                if let Some((row_bytes, row0)) = row_probe {
                    out[0] = dot_f32_fast(x, &row0[..in_dim]);
                    let first_err: std::sync::Mutex<Option<AirError>> = std::sync::Mutex::new(None);
                    shard_rows(&mut out[1..], n_threads, |o_start, o_chunk| {
                        for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                            let o = 1 + o_start + local_o;
                            let row_raw = &bytes[o * row_bytes..(o + 1) * row_bytes];
                            match dq(other, row_raw, in_dim) {
                                Ok(row_f32) if row_f32.len() >= in_dim => {
                                    *dst = dot_f32_fast(x, &row_f32[..in_dim]);
                                }
                                Ok(row_f32) => {
                                    if let Ok(mut g) = first_err.lock() {
                                        g.get_or_insert(AirError::InvalidShape {
                                            expected: vec![in_dim],
                                            actual: vec![row_f32.len()],
                                        });
                                    }
                                    return;
                                }
                                Err(e) => {
                                    if let Ok(mut g) = first_err.lock() {
                                        g.get_or_insert(e);
                                    }
                                    return;
                                }
                            }
                        }
                    });
                    if let Some(e) = first_err.into_inner().ok().flatten() {
                        return Err(e);
                    }
                } else {
                    let elem_count = out_dim.checked_mul(in_dim).ok_or_else(|| {
                        AirError::Quantization("Packed tensor element count overflow".into())
                    })?;
                    let w_f32 = dq(other, bytes, elem_count)?;
                    if w_f32.len() < elem_count {
                        return Err(AirError::InvalidShape {
                            expected: vec![elem_count],
                            actual: vec![w_f32.len()],
                        });
                    }
                    shard_rows(&mut out, n_threads, |o_start, o_chunk| {
                        for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                            let o = o_start + local_o;
                            let row = &w_f32[o * in_dim..(o + 1) * in_dim];
                            *dst = dot_f32_fast(x, row);
                        }
                    });
                }
            }
        }
        Ok(out)
    }

    /// Computes `out = x @ W^T` for `rows` tokens directly from packed `mmap` bytes.
    pub fn matmul_f32_with(
        &self,
        name: &str,
        x: &[f32],
        rows: usize,
        dequant_opt: Option<DequantFn>,
    ) -> Result<Vec<f32>> {
        let (meta, _) = self
            .raw_bytes(name)
            .ok_or_else(|| AirError::Config(format!("Packed tensor '{name}' not found")))?;
        if meta.shape.len() != 2 {
            return Err(AirError::InvalidShape {
                expected: vec![0, x.len() / rows.max(1)],
                actual: meta.shape.clone(),
            });
        }
        let out_dim = meta.shape[0];
        let in_dim = meta.shape[1];
        if rows == 1 {
            return self.matvec_f32_with(name, x, dequant_opt);
        }
        let mut out = Vec::with_capacity(rows * out_dim);
        for r in 0..rows {
            let row_x = &x[r * in_dim..(r + 1) * in_dim];
            out.extend_from_slice(&self.matvec_f32_with(name, row_x, dequant_opt)?);
        }
        Ok(out)
    }
}

#[inline]
fn end_hint(off: usize, len: usize) -> usize {
    off.saturating_add(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mmap_packed_q4_0_matvec_parity_and_memory_savings() {
        let out_dim = 16usize;
        let in_dim = 128usize; // 4 Q4_0 blocks/row
        let blocks_per_row = in_dim / 32;
        let mut raw_q4 = Vec::with_capacity(out_dim * blocks_per_row * 18);
        let mut ref_f32 = vec![0.0f32; out_dim * in_dim];
        let mut block_buf = [0.0f32; 32];

        for o in 0..out_dim {
            for b in 0..blocks_per_row {
                let scale = f16::from_f32(0.05 * (1 + ((o + b) % 5)) as f32);
                raw_q4.extend_from_slice(&scale.to_le_bytes());
                let mut packed = [0u8; 16];
                for (i, slot) in packed.iter_mut().enumerate() {
                    let lo = ((o * 3 + b * 5 + i) % 16) as u8;
                    let hi = ((o * 7 + b * 2 + i) % 16) as u8;
                    *slot = lo | (hi << 4);
                }
                raw_q4.extend_from_slice(&packed);
                dequantize_q4_0_nibble_block(&packed, scale.to_f32(), &mut block_buf);
                let dst = &mut ref_f32[o * in_dim + b * 32..o * in_dim + (b + 1) * 32];
                dst.copy_from_slice(&block_buf);
            }
        }

        // Write temp file and open via zero-copy POSIX mmap.
        let path = std::env::temp_dir().join(format!(
            "air_packed_mmap_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &raw_q4).unwrap();
        let mapped = MappedFile::open(&path).unwrap();
        let mut store = PackedWeightStore::from_mapped(mapped);
        store
            .register_mapped_tensor("w", DType::Q4_0, vec![out_dim, in_dim], 0, raw_q4.len())
            .unwrap();

        let ratio = store.compression_ratio_vs_f32();
        assert!(
            ratio > 7.0,
            "Q4_0 packed store should be >7x smaller than f32, got {ratio:.2}x"
        );

        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.09).sin()).collect();
        let y_packed = store.matvec_f32("w", &x).unwrap();
        for (o, &yp) in y_packed.iter().enumerate() {
            let y_ref = dot_f32_fast(&x, &ref_f32[o * in_dim..(o + 1) * in_dim]);
            assert!(
                (yp - y_ref).abs() < 1e-4,
                "row {o}: packed={yp} ref={y_ref}"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_streaming_row_decode_and_multi_shard_mmap() {
        // Multi-shard F32 mmap + row-by-row callback streaming (using Q4_0 via custom callback)
        let dir = std::env::temp_dir().join(format!(
            "air_multishard_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let s0 = dir.join("shard0.bin");
        let s1 = dir.join("shard1.bin");
        let w0: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
        let w1: Vec<f32> = (0..16).map(|i| (16 - i) as f32 * 0.25).collect();
        let b0: Vec<u8> = w0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1: Vec<u8> = w1.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&s0, &b0).unwrap();
        std::fs::write(&s1, &b1).unwrap();

        let mut store = PackedWeightStore::new();
        let id0 = store.add_mapped_shard(MappedFile::open(&s0).unwrap());
        let id1 = store.add_mapped_shard(MappedFile::open(&s1).unwrap());
        store
            .register_shard_tensor("a", id0, DType::F32, vec![4, 4], 0, b0.len())
            .unwrap();
        store
            .register_shard_tensor("b", id1, DType::F32, vec![4, 4], 0, b1.len())
            .unwrap();

        let x = [1.0f32, -2.0, 0.5, 3.0];
        let ya = store.matvec_f32("a", &x).unwrap();
        let yb = store.matvec_f32("b", &x).unwrap();
        assert_eq!(ya.len(), 4);
        assert_eq!(yb.len(), 4);
        assert!((ya[0] - dot_f32_fast(&x, &w0[..4])).abs() < 1e-6);
        assert!((yb[3] - dot_f32_fast(&x, &w1[12..16])).abs() < 1e-6);

        // Verify exotic callback path streams 1 row (4 elems) per invocation, not 16 elems.
        let mut s_stream = PackedWeightStore::new();
        s_stream.insert_owned("q", DType::PTQ1_0, vec![4, 4], &b0);
        fn row_cb(_dt: DType, raw: &[u8], expected: usize) -> Result<Vec<f32>> {
            assert_eq!(expected, 4, "must stream 1 row at a time, not whole tensor");
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        let ys = s_stream.matvec_f32_with("q", &x, Some(row_cb)).unwrap();
        assert_eq!(ys, ya);

        // Mixing insert_owned and add_mapped_shard in the same store must not alias shard 0.
        let mut mixed = PackedWeightStore::new();
        mixed.insert_owned("owned_t", DType::F32, vec![4, 4], &b0);
        let mid = mixed.add_mapped_shard(MappedFile::open(&s1).unwrap());
        mixed
            .register_shard_tensor("mapped_t", mid, DType::F32, vec![4, 4], 0, b1.len())
            .unwrap();
        assert_eq!(mixed.matvec_f32("owned_t", &x).unwrap(), ya);
        assert_eq!(mixed.matvec_f32("mapped_t", &x).unwrap(), yb);
        assert!(mixed
            .register_shard_tensor("bad", 9, DType::F32, vec![0, 0], 0, 0)
            .is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
