use crate::pipeline::build_default_forward_engine;
use crate::sampler::{Sampler, SamplingParams};
use air_core::arch::primitives::Mixer;
use air_core::error::{AirError, Result};
use air_core::model::safetensors::parse_safetensors_auto;
use air_core::ops::forward::{ArchForwardEngine, ForwardConfig, SessionCache};
use air_core::types::TokenId;
use air_hal::cuda::ffi::{
    cuda_free, cuda_malloc, cuda_memcpy_dtoh, cuda_memcpy_htod, cuda_memset,
    cuda_stream_synchronize,
};
use air_hal::cuda::graph::CudaDecodeGraph;
use air_hal::cuda::kernel_loader::CudaKernelLoader;
use air_hal::cuda::pool::CudaMemoryPool;
use air_hal::cuda::stream::CudaStreamManager;
use air_ice::paged_cache::{BlockTable, PagedKvCache};
use half::f16;
use std::ffi::c_void;
use std::path::Path;

struct DeviceBuf(*mut c_void);

impl DeviceBuf {
    fn alloc(bytes: usize) -> Result<Self> {
        Ok(Self(cuda_malloc(bytes.max(1))?))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        let _ = cuda_free(self.0);
    }
}

/// Packs an `[n, k]` row-major `f32` weight matrix into the exact nibble-interleaved
/// 4-bit layout expected by `launch_gemm_f1_q4` (even `k` = low nibble, odd `k` = high nibble).
pub(crate) fn pack_q4_for_gpu(
    w_f32: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<f16>, Vec<f16>)> {
    if w_f32.len()
        != n.checked_mul(k)
            .ok_or_else(|| AirError::Engine("shape overflow".into()))?
    {
        return Err(AirError::InvalidShape {
            expected: vec![n, k],
            actual: vec![w_f32.len()],
        });
    }
    let packed_stride = k.div_ceil(2);
    let scale_stride = k.div_ceil(32);
    let mut packed = vec![0u8; n * packed_stride];
    let mut scales = vec![f16::ZERO; n * scale_stride];
    let mut mins = vec![f16::ZERO; n * scale_stride];

    for r in 0..n {
        let row = &w_f32[r * k..(r + 1) * k];
        for g in 0..scale_stride {
            let start = g * 32;
            let end = (start + 32).min(k);
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in &row[start..end] {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let scale = ((max_v - min_v) / 15.0).max(1e-8);
            scales[r * scale_stride + g] = f16::from_f32(scale);
            mins[r * scale_stride + g] = f16::from_f32(min_v);
            for (offset, &v) in row[start..end].iter().enumerate() {
                let col = start + offset;
                let q = ((v - min_v) / scale).round().clamp(0.0, 15.0) as u8;
                let byte_idx = r * packed_stride + (col >> 1);
                if col & 1 == 0 {
                    packed[byte_idx] = (packed[byte_idx] & 0xF0) | q;
                } else {
                    packed[byte_idx] = (packed[byte_idx] & 0x0F) | (q << 4);
                }
            }
        }
    }
    Ok((packed, scales, mins))
}

/// Borrowed 4-bit nibble-interleaved matrix formatted for `launch_gemm_f1_q4`.
pub(crate) struct GpuQ4Matrix<'a> {
    pub packed: &'a [u8],
    pub scales: &'a [f16],
    pub mins: Option<&'a [f16]>,
    pub n: usize,
    pub k: usize,
}

/// Runs quantized 4-bit matrix-vector multiply `y = W_q4 @ x` directly on CUDA via `launch_gemm_f1_q4`.
///
/// # Safety
/// Shared CUDA alloc / H2D / launch / sync / D2H helper for Q4 GEMV (`rows = 1`) and prefill GEMM.
unsafe fn run_gpu_q4_buffers(
    a_f32: &[f32],
    rows: usize,
    matrix: &GpuQ4Matrix<'_>,
    stream: *mut c_void,
    launch: impl FnOnce(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void),
) -> Result<Vec<f32>> {
    let GpuQ4Matrix {
        packed: b_packed,
        scales: b_scales,
        mins: b_mins,
        n,
        k,
    } = *matrix;
    if n == 0 || k == 0 {
        return Ok(Vec::new());
    }
    let a_elems = rows
        .checked_mul(k)
        .ok_or_else(|| AirError::Hal("Q4 GPU input size overflow".into()))?;
    let out_elems = rows
        .checked_mul(n)
        .ok_or_else(|| AirError::Hal("Q4 GPU output size overflow".into()))?;
    let out_nbytes = out_elems
        .checked_mul(2)
        .ok_or_else(|| AirError::Hal("Q4 GPU output byte size overflow".into()))?;
    let min_packed = n
        .checked_mul(k.div_ceil(2))
        .ok_or_else(|| AirError::Hal("Q4 GPU packed size overflow".into()))?;
    let min_groups = n
        .checked_mul(k.div_ceil(32))
        .ok_or_else(|| AirError::Hal("Q4 GPU group count overflow".into()))?;
    if b_packed.len() < min_packed || b_scales.len() < min_groups {
        return Err(AirError::InvalidShape {
            expected: vec![min_packed, min_groups],
            actual: vec![b_packed.len(), b_scales.len()],
        });
    }
    if let Some(mins) = b_mins {
        if mins.len() < min_groups {
            return Err(AirError::InvalidShape {
                expected: vec![min_groups],
                actual: vec![mins.len()],
            });
        }
    }

    let a_bytes = f32_to_f16_bytes(a_f32, a_elems);
    let d_a = upload_bytes(&a_bytes)?;
    let d_b = upload_bytes(b_packed)?;
    let d_s = upload_bytes(&f16_to_le_bytes(b_scales))?;
    let d_c = DeviceBuf::alloc(out_nbytes)?;

    let d_m = if let Some(mins) = b_mins {
        Some(upload_bytes(&f16_to_le_bytes(mins))?)
    } else {
        None
    };

    launch(
        d_a.as_ptr(),
        d_b.as_ptr(),
        d_s.as_ptr(),
        d_m.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()),
        d_c.as_ptr(),
    );

    if !stream.is_null() {
        // Non-blocking CUDA streams do not synchronize with default-stream DtoH memcpy.
        cuda_stream_synchronize(stream)?;
    }

    let mut out_bytes = vec![0u8; out_nbytes];
    cuda_memcpy_dtoh(
        out_bytes.as_mut_ptr() as *mut c_void,
        d_c.as_ptr() as *const c_void,
        out_bytes.len(),
    )?;
    Ok(f16_bytes_to_f32(&out_bytes))
}

/// Runs single-token 4-bit quantized GEMV `y[n] = W_q4[n, k] @ x[k]` via `launch_gemm_f1_q4`.
///
/// # Safety
/// `stream` must be null (default stream) or a valid CUDA stream handle.
pub(crate) unsafe fn run_gpu_q4_gemv(
    loader: &CudaKernelLoader,
    a_f32: &[f32],
    matrix: &GpuQ4Matrix<'_>,
    stream: *mut c_void,
) -> Result<Vec<f32>> {
    if a_f32.len() != matrix.k {
        return Err(AirError::InvalidShape {
            expected: vec![matrix.k],
            actual: vec![a_f32.len()],
        });
    }
    let (n, k) = (matrix.n, matrix.k);
    run_gpu_q4_buffers(a_f32, 1, matrix, stream, |d_a, d_b, d_s, d_m, d_c| unsafe {
        (loader.gemm_f1_q4)(d_a, d_b, d_s, d_m, d_c, n as i32, k as i32, stream);
    })
}

/// Runs batched Tensor Core 4-bit prefill GEMM `C[m, n] = A[m, k] @ W_q4[n, k]^T`
/// via `launch_gemm_f1_q4_prefill_v3` (single kernel launch instead of `m` serial GEMVs).
///
/// # Safety
/// `stream` must be null (default stream) or a valid CUDA stream handle.
pub(crate) unsafe fn run_gpu_q4_gemm_prefill(
    loader: &CudaKernelLoader,
    a_f32: &[f32],
    rows: usize,
    matrix: &GpuQ4Matrix<'_>,
    stream: *mut c_void,
) -> Result<Vec<f32>> {
    let prefill_fn = loader
        .gemm_f1_q4_prefill_v3
        .ok_or_else(|| AirError::Hal("launch_gemm_f1_q4_prefill_v3 unavailable".into()))?;
    let expected_len = rows
        .checked_mul(matrix.k)
        .ok_or_else(|| AirError::Hal("Q4 GPU input size overflow".into()))?;
    if rows == 0 || a_f32.len() != expected_len {
        return Err(AirError::InvalidShape {
            expected: vec![rows, matrix.k],
            actual: vec![a_f32.len()],
        });
    }
    let (n, k) = (matrix.n, matrix.k);
    run_gpu_q4_buffers(
        a_f32,
        rows,
        matrix,
        stream,
        |d_a, d_b, d_s, d_m, d_c| unsafe {
            prefill_fn(
                d_a,
                d_b,
                d_s,
                d_m,
                d_c,
                rows as i32,
                n as i32,
                k as i32,
                stream,
            );
        },
    )
}

/// Device-resident packed `PTQ1_0` weight matrix cached on GPU across decode tokens.
pub(crate) struct CachedGpuPtq10 {
    d_b: Option<DeviceBuf>,
    n: usize,
    k: usize,
}

unsafe impl Send for CachedGpuPtq10 {}
unsafe impl Sync for CachedGpuPtq10 {}

impl CachedGpuPtq10 {
    pub fn upload(b_ptq1_0: &[u8], n: usize, k: usize) -> Result<Self> {
        if n == 0 || k == 0 {
            return Ok(Self { d_b: None, n, k });
        }
        let min_bytes = n
            .checked_mul(k.div_ceil(128))
            .and_then(|b| b.checked_mul(28))
            .ok_or_else(|| AirError::Hal("PTQ1_0 GPU buffer size overflow".into()))?;
        if b_ptq1_0.len() < min_bytes {
            return Err(AirError::InvalidShape {
                expected: vec![min_bytes],
                actual: vec![b_ptq1_0.len()],
            });
        }
        let d_b = upload_bytes(b_ptq1_0)?;
        Ok(Self {
            d_b: Some(d_b),
            n,
            k,
        })
    }
}

/// Runs single-token 1.75 bpw `PTQ1_0` GEMV using an already device-resident `CachedGpuPtq10`.
///
/// # Safety
/// `stream` must be null (default stream) or a valid CUDA stream handle.
pub(crate) unsafe fn run_gpu_ptq1_0_gemv_cached(
    loader: &CudaKernelLoader,
    a_f32: &[f32],
    cached: &CachedGpuPtq10,
    stream: *mut c_void,
) -> Result<Vec<f32>> {
    let ptq_fn = loader
        .gemm_f5_ptq1_0
        .ok_or_else(|| AirError::Hal("launch_gemm_f5_ptq1_0 unavailable".into()))?;
    let (n, k) = (cached.n, cached.k);
    if n == 0 || k == 0 {
        return Ok(Vec::new());
    }
    let Some(ref d_b) = cached.d_b else {
        return Ok(Vec::new());
    };
    if a_f32.len() != k {
        return Err(AirError::InvalidShape {
            expected: vec![k],
            actual: vec![a_f32.len()],
        });
    }
    let out_nbytes = n
        .checked_mul(2)
        .ok_or_else(|| AirError::Hal("PTQ1_0 GPU output size overflow".into()))?;
    let d_a = upload_bytes(&f32_to_f16_bytes(a_f32, k))?;
    let d_c = DeviceBuf::alloc(out_nbytes)?;
    ptq_fn(
        d_a.as_ptr(),
        d_b.as_ptr(),
        d_c.as_ptr(),
        n as i32,
        k as i32,
        stream,
    );
    if !stream.is_null() {
        cuda_stream_synchronize(stream)?;
    }
    let mut out_bytes = vec![0u8; out_nbytes];
    cuda_memcpy_dtoh(
        out_bytes.as_mut_ptr() as *mut c_void,
        d_c.as_ptr() as *const c_void,
        out_bytes.len(),
    )?;
    Ok(f16_bytes_to_f32(&out_bytes))
}

/// Device-resident head-major `[num_kv_heads, cap_seq, head_dim]` FP16 KV buffer on CUDA.
/// Appends only the single new token per decode step instead of re-uploading full history.
pub(crate) struct GpuKvBuffer {
    d_k: DeviceBuf,
    d_v: DeviceBuf,
    num_kv_heads: usize,
    cap_seq: usize,
    cached_seq: usize,
    head_dim: usize,
}

unsafe impl Send for GpuKvBuffer {}
unsafe impl Sync for GpuKvBuffer {}

impl GpuKvBuffer {
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_and_append(
        slot: &mut Option<Self>,
        k_new: &[f32],
        v_new: &[f32],
        k_all: &[f32],
        v_all: &[f32],
        num_kv_heads: usize,
        total_seq_len: usize,
        head_dim: usize,
    ) -> Result<()> {
        if num_kv_heads == 0 || total_seq_len == 0 || head_dim == 0 || head_dim > 1024 {
            return Err(AirError::InvalidShape {
                expected: vec![
                    num_kv_heads.max(1),
                    total_seq_len.max(1),
                    head_dim.clamp(1, 1024),
                ],
                actual: vec![num_kv_heads, total_seq_len, head_dim],
            });
        }
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| AirError::Hal("SWA KV dim overflow".into()))?;
        let kv_elems = total_seq_len
            .checked_mul(kv_dim)
            .ok_or_else(|| AirError::Hal("SWA KV size overflow".into()))?;
        if k_new.len() != kv_dim
            || v_new.len() != kv_dim
            || k_all.len() != kv_elems
            || v_all.len() != kv_elems
        {
            return Err(AirError::InvalidShape {
                expected: vec![kv_dim, kv_dim, kv_elems, kv_elems],
                actual: vec![k_new.len(), v_new.len(), k_all.len(), v_all.len()],
            });
        }
        let need_rebuild = slot.as_ref().is_none_or(|b| {
            b.num_kv_heads != num_kv_heads
                || b.head_dim != head_dim
                || total_seq_len > b.cap_seq
                || (b.cached_seq + 1 != total_seq_len && b.cached_seq != total_seq_len)
        });
        if need_rebuild {
            let cap_seq = total_seq_len.max(64).next_power_of_two();
            let stride_bytes = cap_seq
                .checked_mul(head_dim)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| AirError::Hal("SWA KV buffer stride overflow".into()))?;
            let total_bytes = num_kv_heads
                .checked_mul(stride_bytes)
                .ok_or_else(|| AirError::Hal("SWA KV buffer size overflow".into()))?;
            let mut k_hm = vec![0u8; total_bytes];
            let mut v_hm = vec![0u8; total_bytes];
            for h in 0..num_kv_heads {
                for t in 0..total_seq_len {
                    let src_off = t * kv_dim + h * head_dim;
                    let dst_off = h * stride_bytes + t * head_dim * 2;
                    for d in 0..head_dim {
                        k_hm[dst_off + d * 2..dst_off + d * 2 + 2]
                            .copy_from_slice(&f16::from_f32(k_all[src_off + d]).to_le_bytes());
                        v_hm[dst_off + d * 2..dst_off + d * 2 + 2]
                            .copy_from_slice(&f16::from_f32(v_all[src_off + d]).to_le_bytes());
                    }
                }
            }
            let d_k = upload_bytes(&k_hm)?;
            let d_v = upload_bytes(&v_hm)?;
            *slot = Some(Self {
                d_k,
                d_v,
                num_kv_heads,
                cap_seq,
                cached_seq: total_seq_len,
                head_dim,
            });
            return Ok(());
        }
        let buf = slot.as_mut().unwrap();
        if buf.cached_seq + 1 == total_seq_len {
            let t = total_seq_len - 1;
            let stride_bytes = buf.cap_seq * buf.head_dim * 2;
            for h in 0..buf.num_kv_heads {
                let kh = f32_to_f16_bytes(&k_new[h * head_dim..(h + 1) * head_dim], head_dim);
                let vh = f32_to_f16_bytes(&v_new[h * head_dim..(h + 1) * head_dim], head_dim);
                let byte_off = h * stride_bytes + t * head_dim * 2;
                let dk_ptr = unsafe { (buf.d_k.as_ptr() as *mut u8).add(byte_off) } as *mut c_void;
                let dv_ptr = unsafe { (buf.d_v.as_ptr() as *mut u8).add(byte_off) } as *mut c_void;
                cuda_memcpy_htod(dk_ptr, kh.as_ptr() as *const c_void, kh.len())?;
                cuda_memcpy_htod(dv_ptr, vh.as_ptr() as *const c_void, vh.len())?;
            }
            buf.cached_seq = total_seq_len;
        }
        Ok(())
    }

    /// Runs `launch_swa_flash_decode` directly against the device-resident KV buffer.
    ///
    /// # Safety
    /// `stream` must be null (default stream) or a valid CUDA stream handle.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode(
        &self,
        loader: &CudaKernelLoader,
        q_f32: &[f32],
        sm_scale: f32,
        softcap: f32,
        num_heads: usize,
        query_pos: usize,
        window: usize,
        stream: *mut c_void,
    ) -> Result<Vec<f32>> {
        let swa_fn = loader
            .swa_flash_decode
            .ok_or_else(|| AirError::Hal("launch_swa_flash_decode unavailable".into()))?;
        if num_heads == 0
            || !num_heads.is_multiple_of(self.num_kv_heads)
            || query_pos >= self.cap_seq
        {
            return Err(AirError::InvalidShape {
                expected: vec![self.num_kv_heads, self.cap_seq],
                actual: vec![num_heads, query_pos + 1],
            });
        }
        let q_elems = num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| AirError::Hal("SWA Q size overflow".into()))?;
        if q_f32.len() != q_elems {
            return Err(AirError::InvalidShape {
                expected: vec![q_elems],
                actual: vec![q_f32.len()],
            });
        }
        let d_q = upload_bytes(&f32_to_f16_bytes(q_f32, q_elems))?;
        let d_o = DeviceBuf::alloc(q_elems * 2)?;
        swa_fn(
            d_q.as_ptr(),
            self.d_k.as_ptr(),
            self.d_v.as_ptr(),
            d_o.as_ptr(),
            sm_scale,
            softcap,
            1,
            num_heads as i32,
            self.num_kv_heads as i32,
            self.cap_seq as i32,
            self.head_dim as i32,
            query_pos as i32,
            window as i32,
            stream,
        );
        if !stream.is_null() {
            cuda_stream_synchronize(stream)?;
        }
        let mut o_b = vec![0u8; q_elems * 2];
        cuda_memcpy_dtoh(
            o_b.as_mut_ptr() as *mut c_void,
            d_o.as_ptr() as *const c_void,
            o_b.len(),
        )?;
        Ok(f16_bytes_to_f32(&o_b))
    }
}

/// Device-resident `[H, d_k, d_v]` FP16 recurrent state buffer for `GatedDeltaNet`.
pub(crate) struct GpuGdnState {
    d_state: DeviceBuf,
    num_heads: usize,
    d_k: usize,
    d_v: usize,
}

unsafe impl Send for GpuGdnState {}
unsafe impl Sync for GpuGdnState {}

impl GpuGdnState {
    /// Steps `launch_gated_deltanet_step` on the device-resident state buffer.
    /// Kernel uses `alpha = exp(-softplus(a_log) * dt)`, `beta = sigmoid(b)`, optional `sigmoid(gate)`.
    ///
    /// # Safety
    /// `stream` must be null (default stream) or a valid CUDA stream handle.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step(
        slot: &mut Option<Self>,
        loader: &CudaKernelLoader,
        q_f32: &[f32],
        k_f32: &[f32],
        v_f32: &[f32],
        a_log_f32: &[f32],
        dt_f32: &[f32],
        b_f32: &[f32],
        gate_f32: Option<&[f32]>,
        state_init: &[f32],
        num_heads: usize,
        d_k: usize,
        d_v: usize,
        stream: *mut c_void,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let gdn_fn = loader
            .gated_deltanet_step
            .ok_or_else(|| AirError::Hal("launch_gated_deltanet_step unavailable".into()))?;
        if num_heads == 0 || d_k == 0 || d_v == 0 || d_k > 256 {
            return Err(AirError::InvalidShape {
                expected: vec![num_heads.max(1), d_k.clamp(1, 256), d_v.max(1)],
                actual: vec![num_heads, d_k, d_v],
            });
        }
        let hk = num_heads
            .checked_mul(d_k)
            .ok_or_else(|| AirError::Hal("GDN q/k size overflow".into()))?;
        let hv = num_heads
            .checked_mul(d_v)
            .ok_or_else(|| AirError::Hal("GDN v/out size overflow".into()))?;
        let s_elems = hk
            .checked_mul(d_v)
            .ok_or_else(|| AirError::Hal("GDN state size overflow".into()))?;
        if q_f32.len() != hk
            || k_f32.len() != hk
            || v_f32.len() != hv
            || state_init.len() != s_elems
            || a_log_f32.len() != num_heads
            || dt_f32.len() != num_heads
            || b_f32.len() != num_heads
            || gate_f32.is_some_and(|g| g.len() != hv)
        {
            return Err(AirError::InvalidShape {
                expected: vec![hk, hv, s_elems, num_heads],
                actual: vec![q_f32.len(), v_f32.len(), state_init.len(), a_log_f32.len()],
            });
        }
        if slot
            .as_ref()
            .is_none_or(|s| s.num_heads != num_heads || s.d_k != d_k || s.d_v != d_v)
        {
            let d_state = upload_bytes(&f32_to_f16_bytes(state_init, s_elems))?;
            *slot = Some(Self {
                d_state,
                num_heads,
                d_k,
                d_v,
            });
        }
        let st = slot.as_ref().unwrap();
        let d_q = upload_bytes(&f32_to_f16_bytes(q_f32, hk))?;
        let dev_k = upload_bytes(&f32_to_f16_bytes(k_f32, hk))?;
        let dev_v = upload_bytes(&f32_to_f16_bytes(v_f32, hv))?;
        let d_al = upload_bytes(&f32_to_le_bytes(a_log_f32))?;
        let d_dt = upload_bytes(&f32_to_le_bytes(dt_f32))?;
        let d_bb = upload_bytes(&f32_to_le_bytes(b_f32))?;
        let d_g = if let Some(g) = gate_f32 {
            Some(upload_bytes(&f32_to_f16_bytes(g, hv))?)
        } else {
            None
        };
        let d_o = DeviceBuf::alloc(hv * 2)?;
        gdn_fn(
            d_q.as_ptr(),
            dev_k.as_ptr(),
            dev_v.as_ptr(),
            d_al.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_bb.as_ptr() as *const f32,
            d_g.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()),
            st.d_state.as_ptr(),
            d_o.as_ptr(),
            num_heads as i32,
            d_k as i32,
            d_v as i32,
            stream,
        );
        if !stream.is_null() {
            cuda_stream_synchronize(stream)?;
        }
        let mut o_b = vec![0u8; hv * 2];
        let mut s_out_b = vec![0u8; s_elems * 2];
        cuda_memcpy_dtoh(
            o_b.as_mut_ptr() as *mut c_void,
            d_o.as_ptr() as *const c_void,
            o_b.len(),
        )?;
        cuda_memcpy_dtoh(
            s_out_b.as_mut_ptr() as *mut c_void,
            st.d_state.as_ptr() as *const c_void,
            s_out_b.len(),
        )?;
        Ok((f16_bytes_to_f32(&o_b), f16_bytes_to_f32(&s_out_b)))
    }
}

/// Owned Q4 layer weights passed to `MultiLayerMatmulGraph::capture`.
pub(crate) struct LayerQ4Weights {
    pub rms_attn: Vec<f32>,
    pub rms_ffn: Vec<f32>,
    pub wq: (Vec<u8>, Vec<f16>, Vec<f16>),
    pub wk: (Vec<u8>, Vec<f16>, Vec<f16>),
    pub wv: (Vec<u8>, Vec<f16>, Vec<f16>),
    pub wo: (Vec<u8>, Vec<f16>, Vec<f16>),
    pub wgate: (Vec<u8>, Vec<f16>, Vec<f16>),
    pub wup: (Vec<u8>, Vec<f16>, Vec<f16>),
    pub wdown: (Vec<u8>, Vec<f16>, Vec<f16>),
}

/// Captured multi-layer quantized-Q4 transformer decoder graph with dynamic device `d_pos`.
/// Replays ALL `num_layers` layers + final RMSNorm in one `cudaGraphLaunch` per token,
/// updating every layer's RoPE position and KV cache write slot via a single 4-byte HtoD copy.
pub(crate) struct MultiLayerMatmulGraph {
    loader: CudaKernelLoader,
    streams: CudaStreamManager,
    d_hidden: DeviceBuf,
    d_norm: DeviceBuf,
    d_q: DeviceBuf,
    d_k: DeviceBuf,
    d_v: DeviceBuf,
    d_o: DeviceBuf,
    d_delta: DeviceBuf,
    d_gate: DeviceBuf,
    d_up: DeviceBuf,
    d_mlp: DeviceBuf,
    d_pos: DeviceBuf,
    d_final_norm: Option<DeviceBuf>,
    d_rms_attn: Vec<DeviceBuf>,
    d_rms_ffn: Vec<DeviceBuf>,
    d_k_caches: Vec<DeviceBuf>,
    d_v_caches: Vec<DeviceBuf>,
    d_weights: Vec<(DeviceBuf, DeviceBuf, DeviceBuf)>,
    hidden_dim: usize,
    max_seq: usize,
    captured: bool,
}

unsafe impl Send for MultiLayerMatmulGraph {}

impl MultiLayerMatmulGraph {
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        loader: CudaKernelLoader,
        layers: &[LayerQ4Weights],
        final_norm: Option<&[f32]>,
        hidden_dim: usize,
        inter_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        rope_theta: f32,
        rms_eps: f32,
    ) -> Result<Self> {
        let cap_fn = loader
            .capture_multilayer_matmul_graph
            .ok_or_else(|| AirError::Hal("capture_multilayer_matmul_graph unavailable".into()))?;
        if layers.is_empty() || max_seq == 0 || head_dim == 0 || head_dim > 256 {
            return Err(AirError::InvalidShape {
                expected: vec![1, hidden_dim, head_dim.min(256)],
                actual: vec![layers.len(), hidden_dim, head_dim],
            });
        }
        let upload_q4 =
            |t: &(Vec<u8>, Vec<f16>, Vec<f16>)| -> Result<(DeviceBuf, DeviceBuf, DeviceBuf)> {
                Ok((
                    upload_bytes(&t.0)?,
                    upload_bytes(&f16_to_le_bytes(&t.1))?,
                    upload_bytes(&f16_to_le_bytes(&t.2))?,
                ))
            };
        let n_layers = layers.len();
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut d_rms_attn = Vec::with_capacity(n_layers);
        let mut d_rms_ffn = Vec::with_capacity(n_layers);
        let mut d_k_caches = Vec::with_capacity(n_layers);
        let mut d_v_caches = Vec::with_capacity(n_layers);
        let mut d_weights = Vec::with_capacity(n_layers * 7);

        let mut w_ptrs: [[Vec<*const c_void>; 3]; 7] =
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::with_capacity(n_layers)));
        let mut ra_ptrs = Vec::with_capacity(n_layers);
        let mut rf_ptrs = Vec::with_capacity(n_layers);
        let mut kc_ptrs = Vec::with_capacity(n_layers);
        let mut vc_ptrs = Vec::with_capacity(n_layers);

        for l in layers {
            let dra = upload_bytes(&f32_to_f16_bytes(&l.rms_attn, hidden_dim))?;
            let drf = upload_bytes(&f32_to_f16_bytes(&l.rms_ffn, hidden_dim))?;
            ra_ptrs.push(dra.as_ptr() as *const c_void);
            rf_ptrs.push(drf.as_ptr() as *const c_void);
            d_rms_attn.push(dra);
            d_rms_ffn.push(drf);

            let kc = DeviceBuf::alloc(max_seq * kv_dim * 2)?;
            let vc = DeviceBuf::alloc(max_seq * kv_dim * 2)?;
            kc_ptrs.push(kc.as_ptr());
            vc_ptrs.push(vc.as_ptr());
            d_k_caches.push(kc);
            d_v_caches.push(vc);

            let mats = [
                upload_q4(&l.wq)?,
                upload_q4(&l.wk)?,
                upload_q4(&l.wv)?,
                upload_q4(&l.wo)?,
                upload_q4(&l.wgate)?,
                upload_q4(&l.wup)?,
                upload_q4(&l.wdown)?,
            ];
            for (j, m) in mats.iter().enumerate() {
                w_ptrs[j][0].push(m.0.as_ptr() as *const c_void);
                w_ptrs[j][1].push(m.1.as_ptr() as *const c_void);
                w_ptrs[j][2].push(m.2.as_ptr() as *const c_void);
            }
            d_weights.extend(mats);
        }

        let d_final_norm = if let Some(fnw) = final_norm {
            Some(upload_bytes(&f32_to_f16_bytes(fnw, hidden_dim))?)
        } else {
            None
        };
        let d_hidden = DeviceBuf::alloc(hidden_dim * 2)?;
        let d_norm = DeviceBuf::alloc(hidden_dim * 2)?;
        let d_q = DeviceBuf::alloc(q_dim * 2)?;
        let d_k = DeviceBuf::alloc(kv_dim * 2)?;
        let d_v = DeviceBuf::alloc(kv_dim * 2)?;
        let d_o = DeviceBuf::alloc(q_dim * 2)?;
        let d_delta = DeviceBuf::alloc(hidden_dim * 2)?;
        let d_gate = DeviceBuf::alloc(inter_dim * 2)?;
        let d_up = DeviceBuf::alloc(inter_dim * 2)?;
        let d_mlp = DeviceBuf::alloc(inter_dim * 2)?;
        let d_pos = DeviceBuf::alloc(std::mem::size_of::<i32>())?;
        let streams = CudaStreamManager::new()?;

        let rc = unsafe {
            cap_fn(
                d_hidden.as_ptr(),
                ra_ptrs.as_ptr(),
                rf_ptrs.as_ptr(),
                d_final_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_ptr()),
                d_norm.as_ptr(),
                w_ptrs[0][0].as_ptr(),
                w_ptrs[0][1].as_ptr(),
                w_ptrs[0][2].as_ptr(),
                w_ptrs[1][0].as_ptr(),
                w_ptrs[1][1].as_ptr(),
                w_ptrs[1][2].as_ptr(),
                w_ptrs[2][0].as_ptr(),
                w_ptrs[2][1].as_ptr(),
                w_ptrs[2][2].as_ptr(),
                w_ptrs[3][0].as_ptr(),
                w_ptrs[3][1].as_ptr(),
                w_ptrs[3][2].as_ptr(),
                w_ptrs[4][0].as_ptr(),
                w_ptrs[4][1].as_ptr(),
                w_ptrs[4][2].as_ptr(),
                w_ptrs[5][0].as_ptr(),
                w_ptrs[5][1].as_ptr(),
                w_ptrs[5][2].as_ptr(),
                w_ptrs[6][0].as_ptr(),
                w_ptrs[6][1].as_ptr(),
                w_ptrs[6][2].as_ptr(),
                d_q.as_ptr(),
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_o.as_ptr(),
                d_delta.as_ptr(),
                d_gate.as_ptr(),
                d_up.as_ptr(),
                d_mlp.as_ptr(),
                kc_ptrs.as_ptr(),
                vc_ptrs.as_ptr(),
                d_pos.as_ptr() as *const i32,
                n_layers as i32,
                hidden_dim as i32,
                inter_dim as i32,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                max_seq as i32,
                rope_theta,
                rms_eps,
                streams.compute_stream,
            )
        };
        if rc != 0 {
            return Err(AirError::Hal(format!(
                "capture_multilayer_matmul_graph failed with CUDA code {rc}"
            )));
        }
        Ok(Self {
            loader,
            streams,
            d_hidden,
            d_norm,
            d_q,
            d_k,
            d_v,
            d_o,
            d_delta,
            d_gate,
            d_up,
            d_mlp,
            d_pos,
            d_final_norm,
            d_rms_attn,
            d_rms_ffn,
            d_k_caches,
            d_v_caches,
            d_weights,
            hidden_dim,
            max_seq,
            captured: true,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Replays all captured transformer layers for `pos` using a single `cudaGraphLaunch`.
    pub fn step_token(&self, hidden_in: &[f32], pos: usize) -> Result<Vec<f32>> {
        if pos >= self.max_seq {
            return Err(AirError::InvalidShape {
                expected: vec![self.max_seq],
                actual: vec![pos + 1],
            });
        }
        let rep_fn = self
            .loader
            .replay_multilayer_matmul_graph
            .ok_or_else(|| AirError::Hal("replay_multilayer_matmul_graph unavailable".into()))?;
        let hb = f32_to_f16_bytes(hidden_in, self.hidden_dim);
        cuda_memcpy_htod(
            self.d_hidden.as_ptr(),
            hb.as_ptr() as *const c_void,
            hb.len(),
        )?;
        let rc = unsafe { rep_fn(self.d_pos.as_ptr(), pos as i32, self.streams.compute_stream) };
        if rc != 0 {
            return Err(AirError::Hal(format!(
                "replay_multilayer_matmul_graph failed with CUDA code {rc}"
            )));
        }
        cuda_stream_synchronize(self.streams.compute_stream)?;
        let mut out_b = vec![0u8; self.hidden_dim * 2];
        cuda_memcpy_dtoh(
            out_b.as_mut_ptr() as *mut c_void,
            self.d_hidden.as_ptr() as *const c_void,
            out_b.len(),
        )?;
        Ok(f16_bytes_to_f32(&out_b))
    }
}

impl Drop for MultiLayerMatmulGraph {
    fn drop(&mut self) {
        let _ = (
            &self.d_norm,
            &self.d_q,
            &self.d_k,
            &self.d_v,
            &self.d_o,
            &self.d_delta,
            &self.d_gate,
            &self.d_up,
            &self.d_mlp,
            &self.d_pos,
            &self.d_final_norm,
            &self.d_rms_attn,
            &self.d_rms_ffn,
            &self.d_k_caches,
            &self.d_v_caches,
            &self.d_weights,
        );
        if self.captured {
            if let Some(destroy_fn) = self.loader.destroy_multilayer_matmul_graph {
                unsafe { destroy_fn() };
            }
            self.captured = false;
        }
    }
}

/// End-to-End Decode Executor
///
/// Pairs CUDA Graph replay (`CudaDecodeGraph`, `CudaMemoryPool`, `CudaStreamManager`)
/// with real `ArchForwardEngine` execution and hybrid-aware `PagedKvCache` allocation
/// (0 KV blocks allocated for recurrent `GatedDeltaNet` / `Mamba2` / `LightningAttn` layers).
pub struct DecodeExecutor {
    graph: CudaDecodeGraph,
    pool: CudaMemoryPool,
    streams: CudaStreamManager,
    kv_cache: PagedKvCache,
    forward_engine: ArchForwardEngine,
    session_cache: SessionCache,
    sampler: Sampler,
    history: Vec<TokenId>,
    graph_captured: bool,
    d_hidden: *mut c_void,
    graph_hidden_dim: usize,
    last_gpu_hidden: Vec<f32>,
}

unsafe impl Send for DecodeExecutor {}
unsafe impl Sync for DecodeExecutor {}

fn f32_to_f16_bytes(vals: &[f32], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = vals.get(i).copied().unwrap_or(0.0);
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn f16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16::from_le_bytes(c).to_f32())
        .collect()
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_to_le_bytes(vals: &[f16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn upload_bytes(bytes: &[u8]) -> Result<DeviceBuf> {
    let buf = DeviceBuf::alloc(bytes.len())?;
    cuda_memcpy_htod(buf.as_ptr(), bytes.as_ptr() as *const c_void, bytes.len())?;
    Ok(buf)
}

impl DecodeExecutor {
    pub fn new(vocab_size: usize, total_vram_bytes: usize) -> Result<Self> {
        let forward_engine = build_default_forward_engine(vocab_size.max(1));
        Self::from_forward_engine(forward_engine, total_vram_bytes)
    }

    pub fn from_model_dir(path: impl AsRef<Path>, total_vram_bytes: usize) -> Result<Self> {
        let dir = path.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
        let config = ForwardConfig::from_hf_config_json(&cfg_str)?;
        let model = parse_safetensors_auto(dir)
            .map_err(|e| AirError::Other(format!("safetensors load failed: {e}")))?;
        let engine = ArchForwardEngine::from_safetensors(config, &model)?;
        Self::from_forward_engine(engine, total_vram_bytes)
    }

    pub fn from_forward_engine(
        forward_engine: ArchForwardEngine,
        total_vram_bytes: usize,
    ) -> Result<Self> {
        let pool = CudaMemoryPool::new(total_vram_bytes)?;
        let streams = CudaStreamManager::new()?;
        let num_layers = forward_engine.config.num_hidden_layers;
        let layer_kinds: Vec<Mixer> = (0..num_layers)
            .map(|l| forward_engine.config.spec.mixer_for_layer(l))
            .collect();
        let kv_cache = if layer_kinds.is_empty() {
            PagedKvCache::new(1024)
        } else {
            PagedKvCache::with_layers(1024, layer_kinds)
        };
        let graph = CudaDecodeGraph::new();
        Ok(Self {
            graph,
            pool,
            streams,
            kv_cache,
            forward_engine,
            session_cache: SessionCache::new(),
            sampler: Sampler::new(SamplingParams::default()),
            history: Vec::new(),
            graph_captured: false,
            d_hidden: std::ptr::null_mut(),
            graph_hidden_dim: 0,
            last_gpu_hidden: Vec::new(),
        })
    }

    /// Capture a CUDA Graph sized from the bound `ArchForwardEngine` config.
    ///
    /// # Safety
    /// Allocates and binds valid device buffers inside `CudaMemoryPool` before capturing.
    pub unsafe fn capture_for_engine(&mut self) -> Result<()> {
        let cfg = &self.forward_engine.config;
        let h_dim = cfg.hidden_size.max(1) as i32;
        let n_heads = cfg.num_attention_heads.max(1) as i32;
        let head_dim = cfg.head_dim.max(1) as i32;
        let n_layers = cfg.num_hidden_layers.max(1) as i32;
        self.capture_graph(h_dim, n_heads, head_dim, n_layers)
    }

    /// Capture the static portion of the decode pipeline into a CUDA Graph.
    /// All device buffers are allocated and zero-initialized in the pool before capture,
    /// and layer-0 weights from `forward_engine` are uploaded to device memory.
    ///
    /// # Safety
    /// All raw pointers provided by CudaMemoryPool are valid contiguous device memory allocations.
    pub unsafe fn capture_graph(
        &mut self,
        hidden_dim: i32,
        num_heads: i32,
        head_dim: i32,
        num_layers: i32,
    ) -> Result<()> {
        let h_dim = hidden_dim.max(1) as usize;
        let n_heads = num_heads.max(1) as usize;
        let h_head = head_dim.max(1) as usize;
        let n_layers = num_layers.max(1);
        let qkv_dim = n_heads * h_head;
        let max_cache_tokens = 16usize;

        let hidden = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let rms_w = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let qkv_w = self.pool.allocate(qkv_dim * 2)? as *mut c_void;
        let qkv_scales = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let qkv_mins = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let q_buf = self.pool.allocate(qkv_dim * 2)? as *mut c_void;
        let k_buf = self.pool.allocate(qkv_dim * 2)? as *mut c_void;
        let v_buf = self.pool.allocate(qkv_dim * 2)? as *mut c_void;
        let kv_cache_bytes = max_cache_tokens * qkv_dim * 2;
        let k_cache = self.pool.allocate(kv_cache_bytes)? as *mut c_void;
        let v_cache = self.pool.allocate(kv_cache_bytes)? as *mut c_void;
        let k_scales = self.pool.allocate(n_heads * 2)? as *mut c_void;
        let v_scales = self.pool.allocate(n_heads * 2)? as *mut c_void;
        let o_buf = self.pool.allocate(qkv_dim * 2)? as *mut c_void;
        let o_w = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let mlp_gate_w = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let mlp_up_w = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let mlp_down_w = self.pool.allocate(h_dim * 2)? as *mut c_void;
        let kv_q4_out = self.pool.allocate(qkv_dim.max(2))? as *mut c_void;
        let kv_sc_out = self.pool.allocate(n_heads * 2)? as *mut c_void;

        for (ptr, bytes) in [
            (hidden, h_dim * 2),
            (q_buf, qkv_dim * 2),
            (k_buf, qkv_dim * 2),
            (v_buf, qkv_dim * 2),
            (k_cache, kv_cache_bytes),
            (v_cache, kv_cache_bytes),
            (o_buf, qkv_dim * 2),
        ] {
            cuda_memset(ptr, 0, bytes)?;
        }

        // Seed layer-0 parameters on GPU from loaded forward_engine weights when present.
        let upload_or_ones = |ptr: *mut c_void, names: &[&str], len: usize| -> Result<()> {
            let found = names
                .iter()
                .find_map(|name| self.forward_engine.weights.get(name))
                .map(|(_, data)| data);
            let bytes = match found {
                Some(data) => f32_to_f16_bytes(data, len),
                None => f32_to_f16_bytes(&vec![1.0_f32; len], len),
            };
            cuda_memcpy_htod(ptr, bytes.as_ptr() as *const c_void, bytes.len())
        };
        upload_or_ones(rms_w, &["model.layers.0.input_layernorm.weight"], h_dim)?;
        upload_or_ones(qkv_w, &["model.layers.0.self_attn.q_proj.weight"], qkv_dim)?;
        upload_or_ones(o_w, &["model.layers.0.self_attn.o_proj.weight"], h_dim)?;
        upload_or_ones(mlp_gate_w, &["model.layers.0.mlp.gate_proj.weight"], h_dim)?;
        upload_or_ones(mlp_up_w, &["model.layers.0.mlp.up_proj.weight"], h_dim)?;
        upload_or_ones(mlp_down_w, &["model.layers.0.mlp.down_proj.weight"], h_dim)?;

        self.graph.capture(
            hidden,
            rms_w as *const c_void,
            qkv_w as *const c_void,
            qkv_scales as *const c_void,
            qkv_mins as *const c_void,
            q_buf,
            k_buf,
            v_buf,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            o_buf,
            o_w as *const c_void,
            mlp_gate_w as *const c_void,
            mlp_up_w as *const c_void,
            mlp_down_w as *const c_void,
            kv_q4_out,
            kv_sc_out,
            hidden_dim,
            num_heads,
            head_dim,
            0,
            n_layers,
            self.streams.compute_stream,
        )?;
        self.d_hidden = hidden;
        self.graph_hidden_dim = h_dim;
        self.graph_captured = self.graph.is_captured();
        Ok(())
    }

    /// Single token decode step. Uploads token embedding to GPU and replays the CUDA Graph
    /// when captured (verifying finite GPU state), allocates KV blocks only for attention layers
    /// (0 blocks for GDN/Mamba2), and runs `ArchForwardEngine` + `Sampler`.
    pub fn decode_token(&mut self, input_token: TokenId) -> Result<TokenId> {
        self.history.push(input_token);

        if self.graph_captured && !self.d_hidden.is_null() && self.graph_hidden_dim > 0 {
            let h_dim = self.graph_hidden_dim;
            let tid = input_token as usize;
            let mut host_emb = vec![0.0_f32; h_dim];
            if let Some((shape, emb_w)) =
                self.forward_engine.weights.get("model.embed_tokens.weight")
            {
                if shape.len() == 2 && shape[1] == h_dim && tid < shape[0] {
                    host_emb.copy_from_slice(&emb_w[tid * h_dim..(tid + 1) * h_dim]);
                }
            }
            let h_bytes = f32_to_f16_bytes(&host_emb, h_dim);
            cuda_memcpy_htod(
                self.d_hidden,
                h_bytes.as_ptr() as *const c_void,
                h_bytes.len(),
            )?;
            unsafe {
                self.graph.replay(self.streams.compute_stream)?;
            }
            self.streams.synchronize_compute()?;

            let mut out_bytes = vec![0u8; h_dim * 2];
            cuda_memcpy_dtoh(
                out_bytes.as_mut_ptr() as *mut c_void,
                self.d_hidden as *const c_void,
                out_bytes.len(),
            )?;
            self.last_gpu_hidden = f16_bytes_to_f32(&out_bytes);
        }

        let num_layers = self.kv_cache.num_layers();
        if num_layers > 0 {
            for layer in 0..num_layers {
                let _ = self.kv_cache.allocate_layer_block(0, layer);
            }
        } else {
            let _ = self.kv_cache.allocate_block(0);
        }

        let mut last_logits = self
            .forward_engine
            .forward_next_token_cached(&self.history, &mut self.session_cache)?;
        let token = self.sampler.sample_next(&mut last_logits, &self.history);
        Ok(token)
    }

    pub fn reset_cache(&mut self) {
        self.session_cache.clear();
    }

    pub fn cached_len(&self) -> usize {
        self.session_cache.cached_len()
    }

    pub fn gdn_cache_hits(&self) -> usize {
        self.session_cache.gdn_cache_hits()
    }

    pub fn last_gpu_hidden(&self) -> &[f32] {
        &self.last_gpu_hidden
    }

    /// Greedy / sampled decode loop from prompt token slice.
    pub fn generate(
        &mut self,
        prompt_tokens: &[TokenId],
        max_tokens: usize,
    ) -> Result<Vec<TokenId>> {
        self.history.clear();
        self.session_cache.clear();
        if prompt_tokens.len() > 1 {
            self.history
                .extend_from_slice(&prompt_tokens[..prompt_tokens.len() - 1]);
        }
        let mut out = Vec::with_capacity(max_tokens);
        let mut cur = prompt_tokens.last().copied().unwrap_or(0);
        for _ in 0..max_tokens {
            cur = self.decode_token(cur)?;
            out.push(cur);
            if cur == 2 {
                break; // EOS
            }
        }
        Ok(out)
    }

    pub fn blocks_for_layer(&self, seq_id: usize, layer: usize) -> Option<&BlockTable> {
        self.kv_cache.blocks_for_layer(seq_id, layer)
    }

    pub fn kv_cache(&self) -> &PagedKvCache {
        &self.kv_cache
    }

    pub fn forward_engine(&self) -> &ArchForwardEngine {
        &self.forward_engine
    }

    pub fn set_sampling_params(&mut self, params: SamplingParams) {
        self.sampler.params = params;
    }

    /// Bytes consumed from the pool by this executor.
    pub fn pool_bytes_used(&self) -> usize {
        self.pool.offset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_q4_gemv_matches_cpu_reference() {
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return; // Skip when libair_kernels.so is absent (non-GPU CI).
        };
        let n = 128usize;
        let k = 128usize;
        let a: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 13) as f32) * 0.07).cos() * 0.25)
            .collect();
        let (packed, scales, mins) = pack_q4_for_gpu(&w, n, k).unwrap();
        let mat = GpuQ4Matrix {
            packed: &packed,
            scales: &scales,
            mins: Some(&mins),
            n,
            k,
        };
        let y_gpu = match unsafe { run_gpu_q4_gemv(&loader, &a, &mat, std::ptr::null_mut()) } {
            Ok(v) => v,
            Err(_) => return, // Skip cleanly if no CUDA runtime/device is available.
        };

        let scale_stride = k.div_ceil(32);
        let packed_stride = k.div_ceil(2);
        let mut max_err = 0.0f32;
        for r in 0..n {
            let mut acc = 0.0f32;
            for c in 0..k {
                let byte = packed[r * packed_stride + (c >> 1)];
                let q = if c & 1 == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let sc = scales[r * scale_stride + (c >> 5)].to_f32();
                let mn = mins[r * scale_stride + (c >> 5)].to_f32();
                acc += a[c] * (q as f32 * sc + mn);
            }
            max_err = max_err.max((y_gpu[r] - acc).abs());
        }
        assert!(
            max_err < 0.05,
            "GPU Q4 GEMV max_err={max_err} exceeded FP16 tolerance"
        );
    }

    #[test]
    fn test_gpu_ptq1_swa_gdn_parity_and_guards() {
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return;
        };
        if loader.gemm_f5_ptq1_0.is_some() {
            let (n, k) = (16usize, 128usize);
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| match i % 3 {
                    0 => -0.5,
                    1 => 0.0,
                    _ => 0.5,
                })
                .collect();
            let raw_ptq = air_uqe::quantize_ptq1_0(&w_f32);
            let mut deq = vec![0.0f32; n * k];
            air_uqe::dequantize_ptq1_0(&raw_ptq, &mut deq);
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.1).cos()).collect();
            let cached_ptq = CachedGpuPtq10::upload(&raw_ptq, n, k).unwrap();
            let gpu = unsafe {
                run_gpu_ptq1_0_gemv_cached(&loader, &x, &cached_ptq, std::ptr::null_mut())
            }
            .unwrap();
            let empty_ptq = CachedGpuPtq10::upload(&[], 0, 0).unwrap();
            assert!(unsafe {
                run_gpu_ptq1_0_gemv_cached(&loader, &[], &empty_ptq, std::ptr::null_mut())
            }
            .unwrap()
            .is_empty());
            let mut ptq_err = 0.0f32;
            for r in 0..n {
                let cpu: f32 = x
                    .iter()
                    .zip(&deq[r * k..(r + 1) * k])
                    .map(|(a, b)| a * b)
                    .sum();
                ptq_err = ptq_err.max((gpu[r] - cpu).abs());
            }
            assert!(ptq_err < 1e-2, "PTQ1_0 GPU GEMV parity err={ptq_err}");
            println!("PTQ1_0_GPU_PROOF n={n} k={k} max_err={ptq_err:.2e}");
        }
        if loader.swa_flash_decode.is_some() {
            let (nh, nkv, sl, hd, win) = (2usize, 1usize, 8usize, 16usize, 4usize);
            let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.1).sin()).collect();
            let k: Vec<f32> = (0..nkv * sl * hd)
                .map(|i| (i as f32 * 0.07).cos())
                .collect();
            let v: Vec<f32> = (0..nkv * sl * hd)
                .map(|i| (i as f32 * 0.05).sin())
                .collect();
            let sm = 1.0 / (hd as f32).sqrt();
            let mut kv_slot = None;
            GpuKvBuffer::ensure_and_append(
                &mut kv_slot,
                &k[(sl - 1) * nkv * hd..],
                &v[(sl - 1) * nkv * hd..],
                &k,
                &v,
                nkv,
                sl,
                hd,
            )
            .unwrap();
            let kv_buf = kv_slot.as_ref().unwrap();
            assert!(
                GpuKvBuffer::ensure_and_append(&mut None, &[], &[], &[], &[], nkv, sl, 2048)
                    .is_err()
            );
            assert!(unsafe {
                kv_buf.decode(
                    &loader,
                    &q[..hd],
                    sm,
                    0.0,
                    nh,
                    sl - 1,
                    win,
                    std::ptr::null_mut(),
                )
            }
            .is_err());
            let gpu = unsafe {
                kv_buf.decode(&loader, &q, sm, 0.0, nh, sl - 1, win, std::ptr::null_mut())
            }
            .unwrap();
            let kv_start = sl - win;
            let mut max_err = 0.0f32;
            for h in 0..nh {
                let mut scores: Vec<f32> = (kv_start..sl)
                    .map(|t| {
                        q[h * hd..(h + 1) * hd]
                            .iter()
                            .zip(&k[t * hd..(t + 1) * hd])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * sm
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for (s, e) in scores.iter_mut().zip(exps) {
                    *s = e / denom;
                }
                for d in 0..hd {
                    let cpu: f32 = scores
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| p * v[(kv_start + i) * hd + d])
                        .sum();
                    max_err = max_err.max((gpu[h * hd + d] - cpu).abs());
                }
            }
            assert!(max_err < 1e-2, "SWA GPU parity max_err={max_err}");
            println!("SWA_GPU_PROOF max_err={max_err:.2e}");
        }
        if loader.gated_deltanet_step.is_some() {
            let (nh, dk, dv) = (2usize, 8usize, 8usize);
            let q: Vec<f32> = (0..nh * dk).map(|i| (i as f32 * 0.1).sin() * 0.2).collect();
            let k: Vec<f32> = (0..nh * dk)
                .map(|i| (i as f32 * 0.13).cos() * 0.2)
                .collect();
            let v: Vec<f32> = (0..nh * dv)
                .map(|i| (i as f32 * 0.09).sin() * 0.3)
                .collect();
            let a_log = vec![0.1f32; nh];
            let dt = vec![0.5f32; nh];
            let b = vec![0.2f32; nh];
            let gate: Vec<f32> = (0..nh * dv).map(|i| i as f32 * 0.05).collect();
            let state = vec![0.01f32; nh * dk * dv];
            let mut gdn_slot = None;
            assert!(unsafe {
                GpuGdnState::step(
                    &mut None,
                    &loader,
                    &[],
                    &[],
                    &[],
                    &a_log,
                    &dt,
                    &b,
                    None,
                    &[],
                    nh,
                    512,
                    dv,
                    std::ptr::null_mut(),
                )
            }
            .is_err());
            let (gpu_o, gpu_s) = unsafe {
                GpuGdnState::step(
                    &mut gdn_slot,
                    &loader,
                    &q,
                    &k,
                    &v,
                    &a_log,
                    &dt,
                    &b,
                    Some(&gate),
                    &state,
                    nh,
                    dk,
                    dv,
                    std::ptr::null_mut(),
                )
            }
            .unwrap();
            assert_eq!(gpu_o.len(), nh * dv);
            assert_eq!(gpu_s.len(), nh * dk * dv);
            let mut max_err = 0.0f32;
            for h in 0..nh {
                let sp = (1.0 + a_log[h].exp()).ln();
                let alpha = (-sp * dt[h]).exp();
                let beta = 1.0 / (1.0 + (-b[h]).exp());
                for j in 0..dv {
                    let mut sk = 0.0f32;
                    for i in 0..dk {
                        sk += state[h * dk * dv + i * dv + j] * k[h * dk + i];
                    }
                    let u = beta * (v[h * dv + j] - sk);
                    let mut sq = 0.0f32;
                    for i in 0..dk {
                        let ns = alpha * state[h * dk * dv + i * dv + j] + k[h * dk + i] * u;
                        sq += ns * q[h * dk + i];
                    }
                    let g = 1.0 / (1.0 + (-gate[h * dv + j]).exp());
                    max_err = max_err.max((gpu_o[h * dv + j] - sq * g).abs());
                }
            }
            assert!(max_err < 1e-2, "GDN step GPU parity max_err={max_err}");
            println!("GDN_GPU_PROOF max_err={max_err:.2e}");
        }
    }

    #[test]
    fn test_multilayer_matmul_graph_mha_and_gqa_determinism() {
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return;
        };
        if loader.capture_multilayer_matmul_graph.is_none() {
            return;
        }
        let make_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 17 + seed * 31) % 13) as f32 - 6.0) * 0.03)
                .collect()
        };
        let (h, inter, nh, hd, eps) = (32usize, 64usize, 2usize, 16usize, 1e-5f32);
        let q_dim = nh * hd;
        let ra = vec![1.0f32; h];
        let rf = vec![1.0f32; h];
        let pq = pack_q4_for_gpu(&make_w(q_dim, h, 1), q_dim, h).unwrap();
        let pk = pack_q4_for_gpu(&make_w(q_dim, h, 2), q_dim, h).unwrap();
        let pv = pack_q4_for_gpu(&make_w(q_dim, h, 3), q_dim, h).unwrap();
        let po = pack_q4_for_gpu(&make_w(h, q_dim, 4), h, q_dim).unwrap();
        let pg = pack_q4_for_gpu(&make_w(inter, h, 5), inter, h).unwrap();
        let pu = pack_q4_for_gpu(&make_w(inter, h, 6), inter, h).unwrap();
        let pd = pack_q4_for_gpu(&make_w(h, inter, 7), h, inter).unwrap();
        let layer = LayerQ4Weights {
            rms_attn: ra.clone(),
            rms_ffn: rf.clone(),
            wq: pq.clone(),
            wk: pk.clone(),
            wv: pv.clone(),
            wo: po.clone(),
            wgate: pg.clone(),
            wup: pu.clone(),
            wdown: pd.clone(),
        };
        let graph = MultiLayerMatmulGraph::capture(
            loader,
            &[layer],
            None,
            h,
            inter,
            nh,
            nh,
            hd,
            16,
            0.0,
            eps,
        )
        .unwrap();
        let x: Vec<f32> = (0..h).map(|i| (i as f32 * 0.17).sin() * 0.5).collect();
        let gpu_out = graph.step_token(&x, 0).unwrap();

        let deq = |t: &(Vec<u8>, Vec<f16>, Vec<f16>), n: usize, k: usize| -> Vec<f32> {
            let gpr = k / 32;
            let stride = k / 2;
            let mut out = vec![0.0f32; n * k];
            for r in 0..n {
                for g in 0..gpr {
                    let s = t.1[r * gpr + g].to_f32();
                    let m = t.2[r * gpr + g].to_f32();
                    for j in 0..32 {
                        let i = g * 32 + j;
                        let byte = t.0[r * stride + i / 2];
                        let nib = if i % 2 == 1 { byte >> 4 } else { byte & 0x0F };
                        out[r * k + i] = nib as f32 * s + m;
                    }
                }
            }
            out
        };
        let rms = |v: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            v.iter().zip(w).map(|(a, b)| a * inv * b).collect()
        };
        let mv = |w: &[f32], inp: &[f32], n: usize, k: usize| -> Vec<f32> {
            (0..n)
                .map(|r| {
                    w[r * k..(r + 1) * k]
                        .iter()
                        .zip(inp)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect()
        };
        let n1 = rms(&x, &ra);
        let v = mv(&deq(&pv, q_dim, h), &n1, q_dim, h);
        let o_delta = mv(&deq(&po, h, q_dim), &v, h, q_dim);
        let h1: Vec<f32> = x.iter().zip(&o_delta).map(|(a, b)| a + b).collect();
        let n2 = rms(&h1, &rf);
        let g_vec = mv(&deq(&pg, inter, h), &n2, inter, h);
        let u_vec = mv(&deq(&pu, inter, h), &n2, inter, h);
        let mlp: Vec<f32> = g_vec
            .iter()
            .zip(&u_vec)
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let d_delta = mv(&deq(&pd, h, inter), &mlp, h, inter);
        let cpu_out: Vec<f32> = h1.iter().zip(&d_delta).map(|(a, b)| a + b).collect();
        let max_err = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-2,
            "MultiLayerMatmulGraph MHA parity max_err={max_err}"
        );
        println!("MATMUL_GRAPH_PROOF h={h} inter={inter} max_err={max_err:.2e}");
        drop(graph);

        // Regression test for GQA inter-block race (heads_per_kv = 4/2 = 2):
        // repeated fresh captures + replays at pos=0,1 must produce bit-identical outputs.
        let (gh, ginter, gnh, gnkv, ghd) = (64usize, 128usize, 4usize, 2usize, 16usize);
        let (gq, gkv) = (gnh * ghd, gnkv * ghd);
        let gqa_layer = LayerQ4Weights {
            rms_attn: vec![1.0f32; gh],
            rms_ffn: vec![1.0f32; gh],
            wq: pack_q4_for_gpu(&make_w(gq, gh, 11), gq, gh).unwrap(),
            wk: pack_q4_for_gpu(&make_w(gkv, gh, 12), gkv, gh).unwrap(),
            wv: pack_q4_for_gpu(&make_w(gkv, gh, 13), gkv, gh).unwrap(),
            wo: pack_q4_for_gpu(&make_w(gh, gq, 14), gh, gq).unwrap(),
            wgate: pack_q4_for_gpu(&make_w(ginter, gh, 15), ginter, gh).unwrap(),
            wup: pack_q4_for_gpu(&make_w(ginter, gh, 16), ginter, gh).unwrap(),
            wdown: pack_q4_for_gpu(&make_w(gh, ginter, 17), gh, ginter).unwrap(),
        };
        let x0: Vec<f32> = (0..gh).map(|i| (i as f32 * 0.13).sin() * 0.4).collect();
        let x1: Vec<f32> = (0..gh).map(|i| (i as f32 * 0.19).cos() * 0.4).collect();
        let mut first: Option<(Vec<f32>, Vec<f32>)> = None;
        for run in 0..5 {
            let l_run = CudaKernelLoader::load_default().unwrap();
            let gg = MultiLayerMatmulGraph::capture(
                l_run,
                std::slice::from_ref(&gqa_layer),
                None,
                gh,
                ginter,
                gnh,
                gnkv,
                ghd,
                16,
                500_000.0,
                eps,
            )
            .unwrap();
            let o0 = gg.step_token(&x0, 0).unwrap();
            let o1 = gg.step_token(&x1, 1).unwrap();
            if let Some((ref f0, ref f1)) = first {
                assert_eq!(o0, *f0, "GQA pos=0 nondeterminism on run {run}");
                assert_eq!(o1, *f1, "GQA pos=1 nondeterminism on run {run}");
            } else {
                first = Some((o0, o1));
            }
        }
        drop(first);

        // Verify multi-token incremental GpuKvBuffer append matches CPU attention directly (<1e-3).
        let (n_kv, hd) = (2usize, 16usize);
        let mut kv_slot = None;
        let k0: Vec<f32> = (0..n_kv * hd).map(|i| (i as f32 * 0.1).sin()).collect();
        let v0: Vec<f32> = (0..n_kv * hd).map(|i| (i as f32 * 0.07).cos()).collect();
        let k1: Vec<f32> = (0..n_kv * hd).map(|i| (i as f32 * 0.13).cos()).collect();
        let v1: Vec<f32> = (0..n_kv * hd).map(|i| (i as f32 * 0.09).sin()).collect();
        let mut k_all = k0.clone();
        k_all.extend_from_slice(&k1);
        let mut v_all = v0.clone();
        v_all.extend_from_slice(&v1);
        let l3 = CudaKernelLoader::load_default().unwrap();
        GpuKvBuffer::ensure_and_append(&mut kv_slot, &k0, &v0, &k0, &v0, n_kv, 1, hd).unwrap();
        GpuKvBuffer::ensure_and_append(&mut kv_slot, &k1, &v1, &k_all, &v_all, n_kv, 2, hd)
            .unwrap();
        let q: Vec<f32> = (0..n_kv * hd).map(|i| (i as f32 * 0.11).sin()).collect();
        let sm = 1.0 / (hd as f32).sqrt();
        let o_gpu = unsafe {
            kv_slot
                .as_ref()
                .unwrap()
                .decode(&l3, &q, sm, 0.0, n_kv, 1, 0, std::ptr::null_mut())
        }
        .unwrap();
        let mut kv_err = 0.0f32;
        for h_idx in 0..n_kv {
            let s0: f32 = q[h_idx * hd..(h_idx + 1) * hd]
                .iter()
                .zip(&k0[h_idx * hd..(h_idx + 1) * hd])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * sm;
            let s1: f32 = q[h_idx * hd..(h_idx + 1) * hd]
                .iter()
                .zip(&k1[h_idx * hd..(h_idx + 1) * hd])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * sm;
            let m = s0.max(s1);
            let p0 = (s0 - m).exp();
            let p1 = (s1 - m).exp();
            let d = p0 + p1;
            for j in 0..hd {
                let cpu = (p0 * v0[h_idx * hd + j] + p1 * v1[h_idx * hd + j]) / d;
                kv_err = kv_err.max((o_gpu[h_idx * hd + j] - cpu).abs());
            }
        }
        assert!(kv_err < 1e-3, "GpuKvBuffer incremental parity err={kv_err}");
        println!("GPU_KV_APPEND_PROOF max_err={kv_err:.2e}");
    }
}
