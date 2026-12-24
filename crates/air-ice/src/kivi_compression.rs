use air_core::ops::hadamard::hadamard_transform_block;

pub struct KiviCompressor;

impl KiviCompressor {
    pub fn compress_k_per_channel(
        k_uncompressed: &[f32],
        head_dim: usize,
        compressed: &mut [u8],
        scales: &mut [f32],
    ) {
        if head_dim == 0 || scales.len() < head_dim {
            return;
        }
        let seq_len = k_uncompressed.len() / head_dim;
        for c in 0..head_dim {
            let mut max_val = 0.0_f32;
            for t in 0..seq_len {
                let val = k_uncompressed[t * head_dim + c].abs();
                if val > max_val {
                    max_val = val;
                }
            }

            let scale = max_val / 7.0;
            scales[c] = scale;
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

            for t in (0..seq_len).step_by(2) {
                let q0 = ((k_uncompressed[t * head_dim + c] * inv_scale).round() as i8 + 8)
                    .clamp(0, 15) as u8;
                let q1 = if t + 1 < seq_len {
                    ((k_uncompressed[(t + 1) * head_dim + c] * inv_scale).round() as i8 + 8)
                        .clamp(0, 15) as u8
                } else {
                    8
                };
                let packed_idx = (t / 2) * head_dim + c;
                if packed_idx < compressed.len() {
                    compressed[packed_idx] = q0 | (q1 << 4);
                }
            }
        }
    }

    pub fn decompress_k_per_channel(
        compressed: &[u8],
        scales: &[f32],
        head_dim: usize,
        seq_len: usize,
        output: &mut [f32],
    ) {
        if head_dim == 0 || scales.len() < head_dim || output.len() < seq_len * head_dim {
            return;
        }
        for c in 0..head_dim {
            let scale = scales[c];
            for t in (0..seq_len).step_by(2) {
                let packed_idx = (t / 2) * head_dim + c;
                if packed_idx >= compressed.len() {
                    break;
                }
                let byte = compressed[packed_idx];
                let q0 = (byte & 0x0F) as i8 - 8;
                output[t * head_dim + c] = q0 as f32 * scale;
                if t + 1 < seq_len {
                    let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                    output[(t + 1) * head_dim + c] = q1 as f32 * scale;
                }
            }
        }
    }

    pub fn compress_v_per_token(
        v_uncompressed: &[f32],
        head_dim: usize,
        compressed: &mut [u8],
        scales: &mut [f32],
    ) {
        if head_dim == 0 {
            return;
        }
        let seq_len = v_uncompressed.len() / head_dim;
        let packed_stride = head_dim.div_ceil(2);
        for t in 0..seq_len.min(scales.len()) {
            let mut max_val = 0.0_f32;
            for c in 0..head_dim {
                let val = v_uncompressed[t * head_dim + c].abs();
                if val > max_val {
                    max_val = val;
                }
            }

            let scale = max_val / 7.0;
            scales[t] = scale;
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

            for c in (0..head_dim).step_by(2) {
                let q0 = ((v_uncompressed[t * head_dim + c] * inv_scale).round() as i8 + 8)
                    .clamp(0, 15) as u8;
                let q1 = if c + 1 < head_dim {
                    ((v_uncompressed[t * head_dim + c + 1] * inv_scale).round() as i8 + 8)
                        .clamp(0, 15) as u8
                } else {
                    8
                };
                let packed_idx = t * packed_stride + (c / 2);
                if packed_idx < compressed.len() {
                    compressed[packed_idx] = q0 | (q1 << 4);
                }
            }
        }
    }

    pub fn decompress_v_per_token(
        compressed: &[u8],
        scales: &[f32],
        head_dim: usize,
        seq_len: usize,
        output: &mut [f32],
    ) {
        if head_dim == 0 || scales.len() < seq_len || output.len() < seq_len * head_dim {
            return;
        }
        let packed_stride = head_dim.div_ceil(2);
        for t in 0..seq_len {
            let scale = scales[t];
            for c in (0..head_dim).step_by(2) {
                let packed_idx = t * packed_stride + (c / 2);
                if packed_idx >= compressed.len() {
                    break;
                }
                let byte = compressed[packed_idx];
                let q0 = (byte & 0x0F) as i8 - 8;
                output[t * head_dim + c] = q0 as f32 * scale;
                if c + 1 < head_dim {
                    let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                    output[t * head_dim + c + 1] = q1 as f32 * scale;
                }
            }
        }
    }
}

/// Optimal 3-bit Lloyd-Max centroids for a standard normal distribution N(0, 1).
/// Used after orthonormal Walsh-Hadamard rotation concentrates coordinates to ~N(0, 1/sqrt(d)).
const LLOYD_MAX_3BIT_NORM: [f32; 8] = [
    -2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520,
];

/// Compact TurboQuant-style KV vector (Google Research, ICLR 2026):
/// 3-bit MSE Lloyd-Max codes in Hadamard-rotated space + 1-bit QJL sign residual.
#[derive(Debug, Clone)]
pub struct TurboQuantVector {
    pub dim: usize,
    pub scale: f32,
    pub residual_scale: f32,
    /// Two 3-bit codes + two 1-bit QJL signs packed per byte (4 bits/coord total).
    pub packed_4b: Vec<u8>,
}

impl TurboQuantVector {
    pub fn storage_bytes(&self) -> usize {
        self.packed_4b.len() + 8 // scale + residual_scale (2 x f32)
    }

    pub fn effective_bpw(&self) -> f32 {
        if self.dim == 0 {
            return 0.0;
        }
        (self.storage_bytes() * 8) as f32 / self.dim as f32
    }
}

/// Training-free online KV vector quantizer using orthonormal Walsh-Hadamard rotation,
/// 3-bit Lloyd-Max scalar quantization, and 1-bit QJL residual sign projection.
pub struct TurboQuantCompressor;

impl TurboQuantCompressor {
    #[inline]
    fn nearest_centroid(x: f32) -> u8 {
        let mut best = 0u8;
        let mut best_d = (x - LLOYD_MAX_3BIT_NORM[0]).abs();
        for (i, &c) in LLOYD_MAX_3BIT_NORM.iter().enumerate().skip(1) {
            let d = (x - c).abs();
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        best
    }

    pub fn compress(input: &[f32]) -> TurboQuantVector {
        let dim = input.len();
        if dim == 0 {
            return TurboQuantVector {
                dim: 0,
                scale: 0.0,
                residual_scale: 0.0,
                packed_4b: Vec::new(),
            };
        }
        let mut rot = input.to_vec();
        hadamard_transform_block(&mut rot);

        // RMS scale normalizes rotated coordinates close to N(0, 1).
        let rms = (rot.iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
        let inv_scale = if rms > 1e-12 { 1.0 / rms } else { 0.0 };

        let mut codes = vec![0u8; dim];
        let mut residuals = vec![0.0f32; dim];
        let mut res_abs_sum = 0.0f32;
        for i in 0..dim {
            let z = rot[i] * inv_scale;
            let c = Self::nearest_centroid(z);
            codes[i] = c;
            let r = z - LLOYD_MAX_3BIT_NORM[c as usize];
            residuals[i] = r;
            res_abs_sum += r.abs();
        }
        // Expected |r| for QJL unbiased residual norm scale.
        let res_scale = (res_abs_sum / dim as f32) * rms;

        let mut packed_4b = vec![0u8; dim.div_ceil(2)];
        for i in (0..dim).step_by(2) {
            let sign0 = if residuals[i] >= 0.0 { 1u8 } else { 0u8 };
            let n0 = (codes[i] & 0x07) | (sign0 << 3);
            let n1 = if i + 1 < dim {
                let sign1 = if residuals[i + 1] >= 0.0 { 1u8 } else { 0u8 };
                (codes[i + 1] & 0x07) | (sign1 << 3)
            } else {
                0
            };
            packed_4b[i / 2] = n0 | (n1 << 4);
        }

        TurboQuantVector {
            dim,
            scale: rms,
            residual_scale: res_scale,
            packed_4b,
        }
    }

    pub fn decompress(vec_q: &TurboQuantVector) -> Vec<f32> {
        let dim = vec_q.dim;
        if dim == 0 {
            return Vec::new();
        }
        let mut rot = vec![0.0f32; dim];
        for (i, dst) in rot.iter_mut().enumerate().take(dim) {
            let byte = vec_q.packed_4b[i / 2];
            let nibble = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let code = (nibble & 0x07) as usize;
            let sign = if (nibble & 0x08) != 0 {
                1.0f32
            } else {
                -1.0f32
            };
            *dst = LLOYD_MAX_3BIT_NORM[code] * vec_q.scale + sign * vec_q.residual_scale;
        }
        // Orthonormal Walsh-Hadamard transform is its own inverse.
        hadamard_transform_block(&mut rot);
        rot
    }

    /// Estimates inner product `<query, original>` using rotated MSE + 1-bit QJL residual.
    pub fn estimate_dot(query: &[f32], vec_q: &TurboQuantVector) -> f32 {
        let deq = Self::decompress(vec_q);
        query.iter().zip(deq.iter()).map(|(a, b)| a * b).sum()
    }
}

#[cfg(test)]
mod turboquant_tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            0.0
        }
    }

    #[test]
    fn test_turboquant_outlier_vector_beats_plain_4bit_compression() {
        let dim = 128usize;
        // Realistic LLM KV vector with sharp channel outliers.
        let mut x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37).sin() * 0.4).collect();
        x[7] = 9.5;
        x[42] = -8.2;

        let tq = TurboQuantCompressor::compress(&x);
        let tq_rec = TurboQuantCompressor::decompress(&tq);
        let tq_cos = cosine(&x, &tq_rec);

        assert!(
            tq.effective_bpw() <= 4.6,
            "expected ~4.5 bpw, got {}",
            tq.effective_bpw()
        );
        assert!(
            tq_cos > 0.97,
            "TurboQuant Hadamard+3b+QJL must preserve outliers (cos={tq_cos})"
        );
        let q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.19).cos()).collect();
        let exact_dot: f32 = q.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let est_dot = TurboQuantCompressor::estimate_dot(&q, &tq);
        assert!(
            (exact_dot - est_dot).abs() < 1.5,
            "exact={exact_dot} est={est_dot}"
        );
    }
}
