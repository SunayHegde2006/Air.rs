pub struct FlashDecodingPlusPlus;

impl FlashDecodingPlusPlus {
    pub const SPLIT_K: usize = 56;

    /// Split-K online-softmax FlashDecoding++ (uses `SPLIT_K` KV partitions + log-sum-exp merge).
    pub fn decode(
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
        let num_splits = Self::SPLIT_K.min(seq_len).max(1);
        let chunk_len = seq_len.div_ceil(num_splits);

        let mut split_m = vec![f32::NEG_INFINITY; num_splits];
        let mut split_l = vec![0.0_f32; num_splits];
        let mut split_o = vec![0.0_f32; num_splits * head_dim];

        for h in 0..num_heads {
            let q_slice = &q[h * head_dim..(h + 1) * head_dim];
            let out_slice = &mut out[h * head_dim..(h + 1) * head_dim];
            out_slice.fill(0.0);
            split_o.fill(0.0);

            // Pass 1: independent online softmax per KV split
            for s in 0..num_splits {
                let start = s * chunk_len;
                let end = ((s + 1) * chunk_len).min(seq_len);
                if start >= end {
                    split_m[s] = f32::NEG_INFINITY;
                    split_l[s] = 0.0;
                    continue;
                }
                let mut m_local = f32::NEG_INFINITY;
                let mut l_local = 0.0_f32;
                let o_local = &mut split_o[s * head_dim..(s + 1) * head_dim];

                for t in start..end {
                    let k_off = (t * num_heads + h) * head_dim;
                    let k_slice = &k[k_off..k_off + head_dim];
                    let dot: f32 = q_slice
                        .iter()
                        .zip(k_slice.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let score = dot * scale;
                    let m_new = m_local.max(score);
                    let alpha = if m_local.is_finite() {
                        (m_local - m_new).exp()
                    } else {
                        0.0
                    };
                    let beta = (score - m_new).exp();
                    l_local = l_local * alpha + beta;

                    let v_off = (t * num_heads + h) * head_dim;
                    let v_slice = &v[v_off..v_off + head_dim];
                    for d in 0..head_dim {
                        o_local[d] = o_local[d] * alpha + beta * v_slice[d];
                    }
                    m_local = m_new;
                }
                split_m[s] = m_local;
                split_l[s] = l_local;
            }

            // Pass 2: log-sum-exp reduction across splits
            let m_global = split_m
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            if !m_global.is_finite() {
                continue;
            }
            let mut l_global = 0.0_f32;
            for s in 0..num_splits {
                if split_l[s] <= 0.0 || !split_m[s].is_finite() {
                    continue;
                }
                let w = (split_m[s] - m_global).exp();
                l_global += split_l[s] * w;
                let o_local = &split_o[s * head_dim..(s + 1) * head_dim];
                for d in 0..head_dim {
                    out_slice[d] += o_local[d] * w;
                }
            }
            if l_global > 0.0 {
                let inv_l = 1.0 / l_global;
                for v in out_slice.iter_mut() {
                    *v *= inv_l;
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
    fn test_flash_decoding_split_k_matches_fa2_last_row() {
        let (seq_len, num_heads, head_dim) = (130, 4, 16);
        let q_full: Vec<f32> = (0..seq_len * num_heads * head_dim)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        let k: Vec<f32> = (0..seq_len * num_heads * head_dim)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let v: Vec<f32> = (0..seq_len * num_heads * head_dim)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();

        let mut fa2_out = vec![0.0_f32; seq_len * num_heads * head_dim];
        FlashAttention2::prefill(&q_full, &k, &v, &mut fa2_out, seq_len, num_heads, head_dim);

        let last_q = &q_full[(seq_len - 1) * num_heads * head_dim..];
        let mut fd_out = vec![0.0_f32; num_heads * head_dim];
        FlashDecodingPlusPlus::decode(last_q, &k, &v, &mut fd_out, seq_len, num_heads, head_dim);

        let fa2_last = &fa2_out[(seq_len - 1) * num_heads * head_dim..];
        for (a, b) in fd_out.iter().zip(fa2_last.iter()) {
            assert!((a - b).abs() < 1e-5, "fd={a} fa2={b}");
        }
    }
}
