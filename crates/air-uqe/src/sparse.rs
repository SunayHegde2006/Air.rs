pub struct SparseQuantizer;

impl SparseQuantizer {
    pub fn dequantize_block_sparse(
        non_zero_values: &[f32],
        block_indices: &[u32],
        block_size: usize,
        output: &mut [f32],
    ) {
        output.fill(0.0);
        for (b_idx, &target_block) in block_indices.iter().enumerate() {
            let src_offset = b_idx * block_size;
            let dst_offset = target_block as usize * block_size;

            if dst_offset + block_size <= output.len()
                && src_offset + block_size <= non_zero_values.len()
            {
                output[dst_offset..dst_offset + block_size]
                    .copy_from_slice(&non_zero_values[src_offset..src_offset + block_size]);
            }
        }
    }

    /// Dequantize 2:4 semi-structured sparse tensor.
    ///
    /// Every 4-element group has 2 non-zero values in `values` and a 4-bit metadata nibble
    /// (`pos0` in bits `0..2`, `pos1` in bits `2..4`), packed 2 groups per byte in `metadata_bits`.
    pub fn dequantize_2of4_sparse(values: &[f32], metadata_bits: &[u8], output: &mut [f32]) {
        output.fill(0.0);
        let num_groups = (output.len() / 4)
            .min(values.len() / 2)
            .min(metadata_bits.len() * 2);

        for g in 0..num_groups {
            let meta_byte = metadata_bits[g / 2];
            let nibble = if g.is_multiple_of(2) {
                meta_byte & 0x0F
            } else {
                (meta_byte >> 4) & 0x0F
            };
            let pos0 = (nibble & 0x03) as usize;
            let pos1 = ((nibble >> 2) & 0x03) as usize;
            let base = g * 4;
            output[base + pos0] = values[g * 2];
            output[base + pos1] = values[g * 2 + 1];
        }
    }
}
