/// Runtime-dispatched AVX-512F 16-wide FMA GEMM with AVX2+FMA fallback.
pub fn avx512_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: CPU feature detection verified AVX-512F support.
            unsafe {
                avx512_fma_gemm_f32(m, n, k, a, b, c);
            }
            return;
        }
    }
    crate::cpu::avx2::avx2_gemm_f32(m, n, k, a, b, c);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_fma_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_storeu_ps};

    for i in 0..m {
        for p in 0..k {
            let a_ip = a[i * k + p];
            let a_vec = _mm512_set1_ps(a_ip);
            let mut j = 0usize;
            while j + 16 <= n {
                let b_ptr = b.as_ptr().add(p * n + j);
                let c_ptr = c.as_mut_ptr().add(i * n + j);
                let b_vec = _mm512_loadu_ps(b_ptr);
                let c_vec = _mm512_loadu_ps(c_ptr);
                let res = _mm512_fmadd_ps(a_vec, b_vec, c_vec);
                _mm512_storeu_ps(c_ptr, res);
                j += 16;
            }
            while j < n {
                c[i * n + j] += a_ip * b[p * n + j];
                j += 1;
            }
        }
    }
}
