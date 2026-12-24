pub struct OutlierSplitQuantizer;

impl OutlierSplitQuantizer {
    #[inline]
    fn lookup_group_scale(scales: &[f32], group: usize, out_features: usize, col: usize) -> f32 {
        scales
            .get(group * out_features + col)
            .or_else(|| scales.get(group))
            .copied()
            .unwrap_or(1.0)
    }

    /// Dequantize LLM.int8()-style split representation (bulk INT8 + FP32 outlier overrides).
    pub fn dequantize_int8_outlier(
        bulk_int8: &[i8],
        bulk_scales: &[f32],
        outlier_indices: &[usize],
        outlier_values: &[f32],
        output: &mut [f32],
    ) {
        if bulk_scales.is_empty() {
            return;
        }
        let len = bulk_int8.len().min(output.len());
        for (i, &val) in bulk_int8[..len].iter().enumerate() {
            output[i] = val as f32 * bulk_scales[i % bulk_scales.len()];
        }
        for (&idx, &val) in outlier_indices.iter().zip(outlier_values.iter()) {
            if idx < output.len() {
                output[idx] = val;
            }
        }
    }

    /// Dequantize AWQ 4-bit weights packed 8 x 4-bit per `u32`, with packed 8 x 4-bit `qzeros`
    /// and per-group scales: `w = (q - zero) * scale`.
    ///
    /// Layout:
    /// - `packed`: `[in_features, out_features / 8]` row-major `u32` words
    /// - `qzeros`: `[num_groups, out_features / 8]` row-major `u32` words
    /// - `scales`: `[num_groups, out_features]` (or `[num_groups]` broadcast)
    pub fn dequantize_awq_4bit(
        packed: &[u32],
        qzeros: &[u32],
        scales: &[f32],
        out_features: usize,
        group_size: usize,
        output: &mut [f32],
    ) {
        if out_features == 0 || !out_features.is_multiple_of(8) || group_size == 0 {
            return;
        }
        let packed_cols = out_features / 8;
        let in_features = (packed.len() / packed_cols).min(output.len() / out_features);

        for r in 0..in_features {
            let group = r / group_size;
            for c8 in 0..packed_cols {
                let w_word = packed[r * packed_cols + c8];
                let z_word = qzeros.get(group * packed_cols + c8).copied().unwrap_or(0);
                for k in 0..8 {
                    let col = c8 * 8 + k;
                    let shift = k * 4;
                    let q = ((w_word >> shift) & 0x0F) as f32;
                    let z = ((z_word >> shift) & 0x0F) as f32;
                    let scale = Self::lookup_group_scale(scales, group, out_features, col);
                    output[r * out_features + col] = (q - z) * scale;
                }
            }
        }
    }

    /// Dequantize GPTQ 4-bit weights packed 8 rows per `u32`, with packed `qzeros`,
    /// per-group scales, and optional `g_idx` activation-order group mapping: `w = (q - zero) * scale`.
    ///
    /// Layout:
    /// - `qweight`: `[in_features / 8, out_features]` row-major `u32` words
    /// - `qzeros`: `[num_groups, out_features / 8]` row-major `u32` words
    /// - `scales`: `[num_groups, out_features]` (or `[num_groups]` broadcast)
    /// - `g_idx`: optional `[in_features]` mapping each row to its quantization group
    pub fn dequantize_gptq_4bit(
        qweight: &[u32],
        qzeros: &[u32],
        scales: &[f32],
        g_idx: Option<&[u32]>,
        out_features: usize,
        group_size: usize,
        output: &mut [f32],
    ) {
        if out_features == 0 || group_size == 0 || qweight.len() < out_features {
            return;
        }
        let packed_rows = qweight.len() / out_features;
        let in_features = (packed_rows * 8).min(output.len() / out_features);
        let zeros_cols = out_features.div_ceil(8);

        for r8 in 0..in_features.div_ceil(8) {
            for k in 0..8 {
                let r = r8 * 8 + k;
                if r >= in_features {
                    break;
                }
                let group = g_idx
                    .and_then(|idx| idx.get(r).copied())
                    .map_or(r / group_size, |g| g as usize);
                let shift_w = k * 4;
                for col in 0..out_features {
                    let w_word = qweight[r8 * out_features + col];
                    let q = ((w_word >> shift_w) & 0x0F) as f32;
                    let z_word = qzeros
                        .get(group * zeros_cols + col / 8)
                        .copied()
                        .unwrap_or(0);
                    let z = ((z_word >> ((col % 8) * 4)) & 0x0F) as f32;
                    let scale = Self::lookup_group_scale(scales, group, out_features, col);
                    output[r * out_features + col] = (q - z) * scale;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gptq_4bit_with_and_without_g_idx() {
        // 8 rows x 8 cols (qweight is [1, 8]), group_size = 4 => 2 groups
        let mut qweight = [0u32; 8];
        for (col, word) in qweight.iter_mut().enumerate() {
            for r in 0..8usize {
                let q = ((r + col) & 0x0F) as u32;
                *word |= q << (r * 4);
            }
        }
        // qzeros: group 0 has zero=1 for all cols, group 1 has zero=3 for all cols
        let mut z0 = 0u32;
        let mut z1 = 0u32;
        for c in 0..8u32 {
            z0 |= 1 << (c * 4);
            z1 |= 3 << (c * 4);
        }
        let mut scales = vec![0.5_f32; 8];
        scales.extend([0.25_f32; 8]);

        let mut out = vec![0.0_f32; 64];
        OutlierSplitQuantizer::dequantize_gptq_4bit(
            &qweight,
            &[z0, z1],
            &scales,
            None,
            8,
            4,
            &mut out,
        );
        for r in 0..8 {
            let (zero, scale) = if r < 4 { (1.0, 0.5) } else { (3.0, 0.25) };
            for col in 0..8 {
                let expected = (((r + col) & 0x0F) as f32 - zero) * scale;
                assert!((out[r * 8 + col] - expected).abs() < 1e-6);
            }
        }

        // With g_idx reversing the groups per row
        let g_idx = [1u32, 1, 1, 1, 0, 0, 0, 0];
        OutlierSplitQuantizer::dequantize_gptq_4bit(
            &qweight,
            &[z0, z1],
            &scales,
            Some(&g_idx),
            8,
            4,
            &mut out,
        );
        for r in 0..8 {
            let (zero, scale) = if r < 4 { (3.0, 0.25) } else { (1.0, 0.5) };
            for col in 0..8 {
                let expected = (((r + col) & 0x0F) as f32 - zero) * scale;
                assert!((out[r * 8 + col] - expected).abs() < 1e-6);
            }
        }
    }
}
