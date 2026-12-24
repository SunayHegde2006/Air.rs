/// Cache-blocked GEMM with runtime-dispatched AVX2+FMA 8-wide microkernel on x86_64.
pub fn avx2_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature detection verified AVX2 and FMA support.
            unsafe {
                avx2_fma_gemm_f32(m, n, k, a, b, c);
            }
            return;
        }
    }
    scalar_tiled_gemm_f32(m, n, k, a, b, c);
}

pub(crate) fn scalar_tiled_gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    const BK: usize = 64;
    const BN: usize = 64;
    for k0 in (0..k).step_by(BK) {
        let k_end = (k0 + BK).min(k);
        for j0 in (0..n).step_by(BN) {
            let j_end = (j0 + BN).min(n);
            for i in 0..m {
                for p in k0..k_end {
                    let a_ip = a[i * k + p];
                    let b_row = &b[p * n + j0..p * n + j_end];
                    let c_row = &mut c[i * n + j0..i * n + j_end];
                    for (c_val, &b_val) in c_row.iter_mut().zip(b_row.iter()) {
                        *c_val += a_ip * b_val;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_fma_gemm_f32(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    for i in 0..m {
        for p in 0..k {
            let a_ip = a[i * k + p];
            let a_vec = _mm256_set1_ps(a_ip);
            let mut j = 0usize;
            while j + 8 <= n {
                let b_ptr = b.as_ptr().add(p * n + j);
                let c_ptr = c.as_mut_ptr().add(i * n + j);
                let b_vec = _mm256_loadu_ps(b_ptr);
                let c_vec = _mm256_loadu_ps(c_ptr);
                let res = _mm256_fmadd_ps(a_vec, b_vec, c_vec);
                _mm256_storeu_ps(c_ptr, res);
                j += 8;
            }
            while j < n {
                c[i * n + j] += a_ip * b[p * n + j];
                j += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_avx2_gemm_matches_scalar() {
        let (m, n, k) = (7, 19, 13);
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut c_simd = vec![0.25_f32; m * n];
        let mut c_ref = vec![0.25_f32; m * n];
        avx2_gemm_f32(m, n, k, &a, &b, &mut c_simd);
        scalar_tiled_gemm_f32(m, n, k, &a, &b, &mut c_ref);
        for (s, r) in c_simd.iter().zip(c_ref.iter()) {
            assert!((s - r).abs() < 1e-5, "simd={s} ref={r}");
        }
    }
}
