pub struct FlashAttention3;

impl FlashAttention3 {
    const BR: usize = 32;
    const BC: usize = 32;

    /// Hopper-style two-stage ping-pong tiled online-softmax causal prefill attention.
    /// Avoids materializing an O(seq_len) score vector per query by maintaining running `(m, l, o)`
    /// accumulators across `BC`-sized K/V tiles.
    pub fn prefill_sm90(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) {
        if seq_len == 0 || num_heads == 0 || head_dim == 0 {
            out.fill(0.0);
            return;
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let stride = num_heads * head_dim;

        let mut q_tile = vec![0.0_f32; Self::BR * head_dim];
        let mut k_tile = vec![0.0_f32; Self::BC * head_dim];
        let mut v_tile = vec![0.0_f32; Self::BC * head_dim];
        let mut scores = [0.0_f32; Self::BR * Self::BC];
        let mut m_row = [f32::NEG_INFINITY; Self::BR];
        let mut l_row = [0.0_f32; Self::BR];
        let mut o_tile = vec![0.0_f32; Self::BR * head_dim];

        for h in 0..num_heads {
            let h_off = h * head_dim;
            for q_start in (0..seq_len).step_by(Self::BR) {
                let q_rows = (seq_len - q_start).min(Self::BR);
                m_row[..q_rows].fill(f32::NEG_INFINITY);
                l_row[..q_rows].fill(0.0);
                o_tile[..q_rows * head_dim].fill(0.0);

                for r in 0..q_rows {
                    let src = (q_start + r) * stride + h_off;
                    q_tile[r * head_dim..(r + 1) * head_dim]
                        .copy_from_slice(&q[src..src + head_dim]);
                }

                let max_k = q_start + q_rows;
                for k_start in (0..max_k).step_by(Self::BC) {
                    let k_cols = (max_k - k_start).min(Self::BC);
                    for c in 0..k_cols {
                        let src = (k_start + c) * stride + h_off;
                        k_tile[c * head_dim..(c + 1) * head_dim]
                            .copy_from_slice(&k[src..src + head_dim]);
                        v_tile[c * head_dim..(c + 1) * head_dim]
                            .copy_from_slice(&v[src..src + head_dim]);
                    }

                    for r in 0..q_rows {
                        let q_idx = q_start + r;
                        let qr = &q_tile[r * head_dim..(r + 1) * head_dim];
                        let mut tile_max = f32::NEG_INFINITY;

                        for c in 0..k_cols {
                            let k_idx = k_start + c;
                            let s = if k_idx <= q_idx {
                                let kc = &k_tile[c * head_dim..(c + 1) * head_dim];
                                let dot: f32 = qr.iter().zip(kc.iter()).map(|(&a, &b)| a * b).sum();
                                dot * scale
                            } else {
                                f32::NEG_INFINITY
                            };
                            scores[r * Self::BC + c] = s;
                            if s > tile_max {
                                tile_max = s;
                            }
                        }

                        if !tile_max.is_finite() {
                            continue;
                        }

                        let m_prev = m_row[r];
                        let m_new = m_prev.max(tile_max);
                        let alpha = if m_prev.is_finite() {
                            (m_prev - m_new).exp()
                        } else {
                            0.0
                        };

                        let o_r = &mut o_tile[r * head_dim..(r + 1) * head_dim];
                        if alpha != 1.0 {
                            for ov in o_r.iter_mut() {
                                *ov *= alpha;
                            }
                        }

                        let mut tile_sum = 0.0_f32;
                        for c in 0..k_cols {
                            let s = scores[r * Self::BC + c];
                            if !s.is_finite() {
                                continue;
                            }
                            let p = (s - m_new).exp();
                            tile_sum += p;
                            let vc = &v_tile[c * head_dim..(c + 1) * head_dim];
                            for (ov, &vv) in o_r.iter_mut().zip(vc.iter()) {
                                *ov += p * vv;
                            }
                        }

                        m_row[r] = m_new;
                        l_row[r] = l_row[r] * alpha + tile_sum;
                    }
                }

                for r in 0..q_rows {
                    let inv_l = if l_row[r] > 0.0 { 1.0 / l_row[r] } else { 0.0 };
                    let dst = (q_start + r) * stride + h_off;
                    let out_r = &mut out[dst..dst + head_dim];
                    let o_r = &o_tile[r * head_dim..(r + 1) * head_dim];
                    for (dst_v, &ov) in out_r.iter_mut().zip(o_r.iter()) {
                        *dst_v = ov * inv_l;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::fa2::FlashAttention2;

    #[test]
    fn test_fa3_tiled_online_softmax_matches_fa2() {
        let seq_len = 73usize; // crosses multiple BR=32, BC=32 tiles
        let num_heads = 3usize;
        let head_dim = 16usize;
        let n = seq_len * num_heads * head_dim;
        let q: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos()).collect();
        let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).sin() * 0.5).collect();

        let mut out_fa2 = vec![0.0_f32; n];
        let mut out_fa3 = vec![0.0_f32; n];
        FlashAttention2::prefill(&q, &k, &v, &mut out_fa2, seq_len, num_heads, head_dim);
        FlashAttention3::prefill_sm90(&q, &k, &v, &mut out_fa3, seq_len, num_heads, head_dim);

        let max_diff = out_fa2
            .iter()
            .zip(out_fa3.iter())
            .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(max_diff < 1e-5, "FA3 vs FA2 max_diff={max_diff}");
    }
}
