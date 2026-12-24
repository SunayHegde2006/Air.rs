/// NEON 4-wide FMA GEMM on aarch64, falling back to AVX2/tiled scalar on x86_64/other.
pub fn neon_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            aarch64_neon_gemm_f32(m, n, k, a, b, c);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    crate::cpu::avx2::avx2_gemm_f32(m, n, k, a, b, c);
}

#[cfg(target_arch = "aarch64")]
unsafe fn aarch64_neon_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

    for i in 0..m {
        for p in 0..k {
            let a_ip = a[i * k + p];
            let a_vec = vdupq_n_f32(a_ip);
            let mut j = 0usize;
            while j + 4 <= n {
                let b_vec = vld1q_f32(b.as_ptr().add(p * n + j));
                let c_vec = vld1q_f32(c.as_ptr().add(i * n + j));
                let res = vfmaq_f32(c_vec, a_vec, b_vec);
                vst1q_f32(c.as_mut_ptr().add(i * n + j), res);
                j += 4;
            }
            while j < n {
                c[i * n + j] += a_ip * b[p * n + j];
                j += 1;
            }
        }
    }
}
