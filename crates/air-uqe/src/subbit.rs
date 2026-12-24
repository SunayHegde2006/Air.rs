use half::f16;

pub const Q1_0_BLOCK_SIZE: usize = 128;
pub const Q1_0_G128_BLOCK_BYTES: usize = 18;
pub const PTQ1_0_BLOCK_SIZE: usize = 128;
pub const PTQ1_0_BLOCK_BYTES: usize = 28;
pub const PQ2_0_BLOCK_SIZE: usize = 128;
pub const PQ2_0_BLOCK_BYTES: usize = 34;
pub const TQ1_0_BLOCK_SIZE: usize = 256;
pub const TQ1_0_BLOCK_BYTES: usize = 54;
pub const TQ2_0_BLOCK_SIZE: usize = 256;
pub const TQ2_0_BLOCK_BYTES: usize = 66;

/// Exact 16-level QLoRA NormalFloat4 (NF4) quantile codebook.
pub const NF4_LUT: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

pub struct SubBitQuantizer;

impl SubBitQuantizer {
    pub fn dequantize_bitnet_b158(packed_trits: &[u8], scale: f32, output: &mut [f32]) {
        // BitNet b1.58 packs 5 trits (-1, 0, +1) into 1 byte (3^5 = 243 < 256)
        let mut out_idx = 0;
        for &byte in packed_trits {
            let mut val = byte as u32;
            for _ in 0..5 {
                if out_idx < output.len() {
                    let trit = (val % 3) as i8 - 1;
                    output[out_idx] = trit as f32 * scale;
                    out_idx += 1;
                    val /= 3;
                }
            }
        }
    }

    pub fn dequantize_ternary_2bit(packed: &[u8], scale: f32, output: &mut [f32]) {
        for (i, &byte) in packed.iter().enumerate() {
            for shift in (0..8).step_by(2) {
                let out_i = i * 4 + (shift / 2);
                if out_i < output.len() {
                    let code = (byte >> shift) & 0x03;
                    let val = match code {
                        0 => 0.0,
                        1 => 1.0,
                        2 => -1.0,
                        _ => 0.0,
                    };
                    output[out_i] = val * scale;
                }
            }
        }
    }

    /// Universal Ternary Weight Format (UTWF): 16 ternary weights packed 2 bits/weight per `u32`.
    pub fn dequantize_ternary_utwf(packed_words: &[u32], scale: f32, output: &mut [f32]) {
        for (w_idx, &word) in packed_words.iter().enumerate() {
            for slot in 0..16 {
                let out_i = w_idx * 16 + slot;
                if out_i >= output.len() {
                    return;
                }
                let code = (word >> (slot * 2)) & 0x03;
                let trit = match code {
                    1 => 1.0_f32,
                    2 => -1.0_f32,
                    _ => 0.0_f32,
                };
                output[out_i] = trit * scale;
            }
        }
    }

    /// Dequantize QLoRA NF4 packed nibbles (`low` = even index, `high` = odd index)
    /// scaled by per-block `absmax` values.
    pub fn dequantize_nf4(packed: &[u8], absmax: &[f32], block_size: usize, output: &mut [f32]) {
        if block_size == 0 || absmax.is_empty() {
            return;
        }
        for (i, &byte) in packed.iter().enumerate() {
            let idx0 = i * 2;
            if idx0 < output.len() {
                let s0 = absmax[(idx0 / block_size).min(absmax.len() - 1)];
                output[idx0] = NF4_LUT[(byte & 0x0F) as usize] * s0;
            }
            let idx1 = idx0 + 1;
            if idx1 < output.len() {
                let s1 = absmax[(idx1 / block_size).min(absmax.len() - 1)];
                output[idx1] = NF4_LUT[((byte >> 4) & 0x0F) as usize] * s1;
            }
        }
    }

    /// Dequantize BitNet b1 1-bit packed weights (`1 => +scale`, `0 => -scale`).
    pub fn dequantize_bitnet_b1(packed_bits: &[u8], scale: f32, output: &mut [f32]) {
        for (byte_idx, &byte) in packed_bits.iter().enumerate() {
            for bit in 0..8 {
                let out_i = byte_idx * 8 + bit;
                if out_i >= output.len() {
                    return;
                }
                output[out_i] = if ((byte >> bit) & 1) != 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
    }

    /// Dequantize PrismML Bonsai Q1_0_g128 blocks (`18B -> 128` weights: `[d: f16, qs: [u8; 16]]`).
    pub fn dequantize_q1_0_g128(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<Q1_0_G128_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(Q1_0_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            Self::dequantize_bitnet_b1(&blk[2..18], d, out_blk);
        }
    }

    /// Quantize `f32` values into PrismML Bonsai Q1_0_g128 (`18B` per 128-element block).
    pub fn quantize_q1_0_g128(input: &[f32]) -> Vec<u8> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut out =
            Vec::with_capacity(input.len().div_ceil(Q1_0_BLOCK_SIZE) * Q1_0_G128_BLOCK_BYTES);
        for chunk in input.chunks(Q1_0_BLOCK_SIZE) {
            let mut block = [0.0_f32; Q1_0_BLOCK_SIZE];
            block[..chunk.len()].copy_from_slice(chunk);

            let mean_abs = block.iter().map(|w| w.abs()).sum::<f32>() / Q1_0_BLOCK_SIZE as f32;
            out.extend_from_slice(&f16::from_f32(mean_abs).to_le_bytes());

            for byte_idx in 0..16 {
                let mut byte = 0u8;
                for bit in 0..8 {
                    if block[byte_idx * 8 + bit] >= 0.0 {
                        byte |= 1 << bit;
                    }
                }
                out.push(byte);
            }
        }
        out
    }

    /// Dequantize PrismML Bonsai PTQ1_0 ternary blocks (`28B -> 128` weights: `[d: f16, trits: [u8; 26]]`).
    pub fn dequantize_ptq1_0(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<PTQ1_0_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(PTQ1_0_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            Self::dequantize_bitnet_b158(&blk[2..28], d, out_blk);
        }
    }

    /// Quantize `f32` values into PrismML Bonsai PTQ1_0 (`28B` per 128-element block, 5 base-3 trits/byte).
    pub fn quantize_ptq1_0(input: &[f32]) -> Vec<u8> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut out =
            Vec::with_capacity(input.len().div_ceil(PTQ1_0_BLOCK_SIZE) * PTQ1_0_BLOCK_BYTES);
        for chunk in input.chunks(PTQ1_0_BLOCK_SIZE) {
            let mut block = [0.0_f32; PTQ1_0_BLOCK_SIZE];
            block[..chunk.len()].copy_from_slice(chunk);

            let mean_abs = block.iter().map(|w| w.abs()).sum::<f32>() / PTQ1_0_BLOCK_SIZE as f32;
            let mut trits = [0i8; PTQ1_0_BLOCK_SIZE];
            let mut sum_wq = 0.0_f32;
            let mut sum_q2 = 0.0_f32;

            if mean_abs > 0.0 {
                let inv = 1.0 / mean_abs;
                for (i, &w) in block.iter().enumerate() {
                    let q = (w * inv).round().clamp(-1.0, 1.0) as i8;
                    trits[i] = q;
                    let qf = q as f32;
                    sum_wq += w * qf;
                    sum_q2 += qf * qf;
                }
            }

            let d = if sum_q2 > 0.0 {
                sum_wq / sum_q2
            } else {
                mean_abs
            };
            out.extend_from_slice(&f16::from_f32(d).to_le_bytes());

            for b in 0..26 {
                let mut packed = 0u8;
                let mut pow3 = 1u8;
                for k in 0..5 {
                    let idx = b * 5 + k;
                    let digit = if idx < PTQ1_0_BLOCK_SIZE {
                        (trits[idx] + 1) as u8
                    } else {
                        1
                    };
                    packed += digit * pow3;
                    if k < 4 {
                        pow3 *= 3;
                    }
                }
                out.push(packed);
            }
        }
        out
    }

    /// Dequantize PrismML Bonsai PQ2_0 blocks (`34B -> 128` weights: `[d: f16, qs: [u8; 32]]`).
    /// Each 2-bit slot decodes as `0 -> 0.0`, `1 -> +1.0`, `2 -> -1.0`, `3 -> 0.5`.
    pub fn dequantize_pq2_0(raw_blocks: &[u8], output: &mut [f32]) {
        const PQ2_LUT: [f32; 4] = [0.0, 1.0, -1.0, 0.5];
        for (blk, out_blk) in raw_blocks
            .as_chunks::<PQ2_0_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(PQ2_0_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for (byte_idx, &byte) in blk[2..34].iter().enumerate() {
                for slot in 0..4 {
                    let idx = byte_idx * 4 + slot;
                    if idx >= out_blk.len() {
                        break;
                    }
                    out_blk[idx] = PQ2_LUT[((byte >> (slot * 2)) & 0x03) as usize] * d;
                }
            }
        }
    }
}

pub fn dequantize_bitnet_b1(packed_bits: &[u8], scale: f32, output: &mut [f32]) {
    SubBitQuantizer::dequantize_bitnet_b1(packed_bits, scale, output);
}

pub fn dequantize_q1_0_g128(raw_blocks: &[u8], output: &mut [f32]) {
    SubBitQuantizer::dequantize_q1_0_g128(raw_blocks, output);
}

pub fn quantize_q1_0_g128(input: &[f32]) -> Vec<u8> {
    SubBitQuantizer::quantize_q1_0_g128(input)
}

pub fn dequantize_ptq1_0(raw_blocks: &[u8], output: &mut [f32]) {
    SubBitQuantizer::dequantize_ptq1_0(raw_blocks, output);
}

pub fn quantize_ptq1_0(input: &[f32]) -> Vec<u8> {
    SubBitQuantizer::quantize_ptq1_0(input)
}

pub fn dequantize_pq2_0(raw_blocks: &[u8], output: &mut [f32]) {
    SubBitQuantizer::dequantize_pq2_0(raw_blocks, output);
}

/// Dequantize GGML `TQ1_0` superblocks (`54B -> 256` weights = `1.6875 bpw`: `[qs: [u8; 48], qh: [u8; 4], d: f16]`).
pub fn dequantize_tq1_0(raw_blocks: &[u8], output: &mut [f32]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    for (blk, out_blk) in raw_blocks
        .as_chunks::<TQ1_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(output.chunks_mut(TQ1_0_BLOCK_SIZE))
    {
        let qs = &blk[0..48];
        let qh = &blk[48..52];
        let d = f16::from_le_bytes([blk[52], blk[53]]).to_f32();
        let mut idx = 0usize;

        for &p3 in &POW3 {
            for &b in &qs[..32] {
                if idx >= out_blk.len() {
                    return;
                }
                let q = b.wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32;
                out_blk[idx] = (xi - 1) as f32 * d;
                idx += 1;
            }
        }
        for &p3 in &POW3 {
            for &b in &qs[32..48] {
                if idx >= out_blk.len() {
                    return;
                }
                let q = b.wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32;
                out_blk[idx] = (xi - 1) as f32 * d;
                idx += 1;
            }
        }
        for &p3 in &POW3[..4] {
            for &b in qh {
                if idx >= out_blk.len() {
                    return;
                }
                let q = b.wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32;
                out_blk[idx] = (xi - 1) as f32 * d;
                idx += 1;
            }
        }
    }
}

/// Dequantize GGML `TQ2_0` superblocks (`66B -> 256` weights = `2.0625 bpw`: `[qs: [u8; 64], d: f16]`).
pub fn dequantize_tq2_0(raw_blocks: &[u8], output: &mut [f32]) {
    for (blk, out_blk) in raw_blocks
        .as_chunks::<TQ2_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(output.chunks_mut(TQ2_0_BLOCK_SIZE))
    {
        let qs = &blk[0..64];
        let d = f16::from_le_bytes([blk[64], blk[65]]).to_f32();
        let mut idx = 0usize;

        for chunk in qs.as_chunks::<32>().0 {
            for l in 0..4 {
                for &b in chunk {
                    if idx >= out_blk.len() {
                        return;
                    }
                    let q = ((b >> (l * 2)) & 0x03) as i32;
                    out_blk[idx] = (q - 1) as f32 * d;
                    idx += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitnet_b1_decode_and_truncation() {
        let mut out = vec![0.0_f32; 11];
        dequantize_bitnet_b1(&[0b1010_0101, 0b0000_0110], 2.5, &mut out);
        assert_eq!(
            out,
            vec![2.5, -2.5, 2.5, -2.5, -2.5, 2.5, -2.5, 2.5, -2.5, 2.5, 2.5]
        );
    }

    #[test]
    fn test_q1_0_g128_roundtrip_and_bounds() {
        let input: Vec<f32> = (0..128)
            .map(|i| if i % 3 == 0 { -1.5 } else { 1.5 })
            .collect();
        let encoded = quantize_q1_0_g128(&input);
        assert_eq!(encoded.len(), Q1_0_G128_BLOCK_BYTES);

        let mut decoded = vec![0.0_f32; 128];
        dequantize_q1_0_g128(&encoded, &mut decoded);
        assert_eq!(decoded, input);

        // Truncated raw input writes nothing; partial output stops safely.
        let mut short_out = vec![9.0_f32; 10];
        dequantize_q1_0_g128(&encoded[..17], &mut short_out);
        assert_eq!(short_out, vec![9.0; 10]);

        dequantize_q1_0_g128(&encoded, &mut short_out);
        assert_eq!(short_out, input[..10]);
        assert!(quantize_q1_0_g128(&[]).is_empty());
    }

    #[test]
    fn test_ptq1_0_roundtrip_and_malformed() {
        let input: Vec<f32> = (0..128)
            .map(|i| match i % 3 {
                0 => 2.0,
                1 => 0.0,
                _ => -2.0,
            })
            .collect();
        let encoded = quantize_ptq1_0(&input);
        assert_eq!(encoded.len(), PTQ1_0_BLOCK_BYTES);

        let mut decoded = vec![0.0_f32; 128];
        dequantize_ptq1_0(&encoded, &mut decoded);
        assert_eq!(decoded, input);

        // Malformed base-3 byte >= 243 must not panic.
        let mut malformed = vec![0xFFu8; PTQ1_0_BLOCK_BYTES];
        malformed[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        dequantize_ptq1_0(&malformed, &mut decoded);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(quantize_ptq1_0(&[]).is_empty());
    }

    #[test]
    fn test_pq2_0_decode_and_partial_output() {
        let mut raw = vec![0u8; PQ2_0_BLOCK_BYTES + 5]; // 5 trailing truncated bytes
        raw[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        // slots: 0 -> 0.0, 1 -> +1.0, 2 -> -1.0, 3 -> 0.5 => byte = 0 | (1<<2) | (2<<4) | (3<<6) = 0xE4
        raw[2..34].fill(0xE4);

        let mut out = vec![0.0_f32; 128];
        dequantize_pq2_0(&raw, &mut out);
        assert_eq!(&out[0..4], &[0.0, 2.0, -2.0, 1.0]);
        assert_eq!(&out[124..128], &[0.0, 2.0, -2.0, 1.0]);

        let mut short_out = vec![0.0_f32; 3];
        dequantize_pq2_0(&raw, &mut short_out);
        assert_eq!(short_out, vec![0.0, 2.0, -2.0]);
    }

    #[test]
    fn test_tq1_0_and_tq2_0_decode() {
        let mut tq1 = [0xFFu8; TQ1_0_BLOCK_BYTES];
        tq1[52..54].copy_from_slice(&f16::from_f32(1.5).to_le_bytes());
        let mut out1 = vec![0.0_f32; TQ1_0_BLOCK_SIZE];
        dequantize_tq1_0(&tq1, &mut out1);
        assert!(out1.iter().all(|&v| (v - 1.5).abs() < 1e-5));

        let mut tq2 = [0x92u8; TQ2_0_BLOCK_BYTES];
        tq2[64..66].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        let mut out2 = vec![0.0_f32; TQ2_0_BLOCK_SIZE];
        dequantize_tq2_0(&tq2, &mut out2);
        assert!((out2[0] - 2.0).abs() < 1e-5);
        assert!((out2[32] - (-2.0)).abs() < 1e-5);
        assert!((out2[64] - 0.0).abs() < 1e-5);
        assert!((out2[96] - 2.0).abs() < 1e-5);
    }
}
