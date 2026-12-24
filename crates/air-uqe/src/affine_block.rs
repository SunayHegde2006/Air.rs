use half::f16;

pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q4_1_BLOCK_SIZE: usize = 32;
pub const Q4_1_BLOCK_BYTES: usize = 20;
pub const Q5_0_BLOCK_SIZE: usize = 32;
pub const Q5_0_BLOCK_BYTES: usize = 22;
pub const Q5_1_BLOCK_SIZE: usize = 32;
pub const Q5_1_BLOCK_BYTES: usize = 24;
pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const QK_K: usize = 256;
pub const Q2_K_BLOCK_BYTES: usize = 84;
pub const Q3_K_BLOCK_BYTES: usize = 110;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q8_K_BLOCK_BYTES: usize = 292;

#[inline]
fn dequantize_q4_0_block(qs: &[u8], scale: f32, out_block: &mut [f32]) {
    air_core::model::gguf_parser::dequantize_q4_0_nibble_block(qs, scale, out_block);
}

#[inline]
fn dequantize_q4_1_block(qs: &[u8], scale: f32, min: f32, out_block: &mut [f32]) {
    for i in 0..16 {
        let byte = qs[i];
        let q0 = (byte & 0x0F) as f32;
        let q1 = ((byte >> 4) & 0x0F) as f32;
        out_block[i] = q0 * scale + min;
        out_block[i + 16] = q1 * scale + min;
    }
}

#[inline]
fn dequantize_q5_block(qh: u32, qs: &[u8], d: f32, m: f32, bias: i32, out_block: &mut [f32]) {
    for j in 0..16 {
        let xh_0 = ((qh >> j) << 4) as u8 & 0x10;
        let xh_1 = (qh >> (j + 12)) as u8 & 0x10;
        let x0 = ((qs[j] & 0x0F) | xh_0) as i32 + bias;
        let x1 = ((qs[j] >> 4) | xh_1) as i32 + bias;
        out_block[j] = x0 as f32 * d + m;
        out_block[j + 16] = x1 as f32 * d + m;
    }
}

/// Dequantize Q4_0 blocks (32 elements per block, 16 packed bytes, signed [-8, 7]).
pub fn dequantize_q4_0(packed: &[u8], scales: &[f32], output: &mut [f32]) {
    let block_size = Q4_0_BLOCK_SIZE;
    let num_blocks = (packed.len() / 16)
        .min(scales.len())
        .min(output.len() / block_size);

    for b in 0..num_blocks {
        dequantize_q4_0_block(
            &packed[b * 16..(b + 1) * 16],
            scales[b],
            &mut output[b * block_size..(b + 1) * block_size],
        );
    }
}

/// Dequantize raw GGML Q4_0 blocks (`[d: f16 (2B), qs: [u8; 16]]`, 18 bytes -> 32 elements).
pub fn dequantize_q4_0_blocks(raw: &[u8], output: &mut [f32]) {
    air_core::model::gguf_parser::dequantize_q4_0_blocks(raw, output);
}

/// Quantize `f32` values into Q4_0 (16 packed bytes + 1 scale per 32-element block).
/// Partial trailing blocks are zero-padded to 32 elements.
pub fn quantize_q4_0(input: &[f32]) -> (Vec<u8>, Vec<f32>) {
    if input.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let num_blocks = input.len().div_ceil(Q4_0_BLOCK_SIZE);
    let mut packed = Vec::with_capacity(num_blocks * 16);
    let mut scales = Vec::with_capacity(num_blocks);

    for chunk in input.chunks(Q4_0_BLOCK_SIZE) {
        let mut block = [0.0_f32; Q4_0_BLOCK_SIZE];
        block[..chunk.len()].copy_from_slice(chunk);

        let max_abs = block.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales.push(scale);

        for i in 0..16 {
            let q0 = if scale > 0.0 {
                ((block[i] * inv_scale).round() as i32 + 8).clamp(0, 15) as u8
            } else {
                8
            };
            let q1 = if scale > 0.0 {
                ((block[i + 16] * inv_scale).round() as i32 + 8).clamp(0, 15) as u8
            } else {
                8
            };
            packed.push(q0 | (q1 << 4));
        }
    }

    (packed, scales)
}

/// Dequantize Q4_1 blocks (32 elements per block, 16 packed bytes, unsigned [0, 15] * scale + min).
pub fn dequantize_q4_1(packed: &[u8], scales: &[f32], mins: &[f32], output: &mut [f32]) {
    let block_size = Q4_1_BLOCK_SIZE;
    let num_blocks = (packed.len() / 16)
        .min(scales.len())
        .min(mins.len())
        .min(output.len() / block_size);

    for b in 0..num_blocks {
        dequantize_q4_1_block(
            &packed[b * 16..(b + 1) * 16],
            scales[b],
            mins[b],
            &mut output[b * block_size..(b + 1) * block_size],
        );
    }
}

/// Dequantize raw GGML Q4_1 blocks (`[d: f16 (2B), m: f16 (2B), qs: [u8; 16]]`, 20 bytes -> 32 elements).
pub fn dequantize_q4_1_blocks(raw: &[u8], output: &mut [f32]) {
    let num_blocks = (raw.len() / Q4_1_BLOCK_BYTES).min(output.len() / Q4_1_BLOCK_SIZE);
    for b in 0..num_blocks {
        let blk = &raw[b * Q4_1_BLOCK_BYTES..(b + 1) * Q4_1_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        dequantize_q4_1_block(
            &blk[4..20],
            d,
            m,
            &mut output[b * Q4_1_BLOCK_SIZE..(b + 1) * Q4_1_BLOCK_SIZE],
        );
    }
}

/// Dequantize GGML Q5_0 blocks (`[d: f16 (2B), qh: [u8; 4], qs: [u8; 16]]`, 22 bytes -> 32 elements).
pub fn dequantize_q5_0(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q5_0_BLOCK_BYTES).min(output.len() / Q5_0_BLOCK_SIZE);
    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        dequantize_q5_block(
            qh,
            &blk[6..22],
            d,
            0.0,
            -16,
            &mut output[b * Q5_0_BLOCK_SIZE..(b + 1) * Q5_0_BLOCK_SIZE],
        );
    }
}

/// Dequantize GGML Q5_1 blocks (`[d: f16 (2B), m: f16 (2B), qh: [u8; 4], qs: [u8; 16]]`, 24 bytes -> 32 elements).
pub fn dequantize_q5_1(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q5_1_BLOCK_BYTES).min(output.len() / Q5_1_BLOCK_SIZE);
    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q5_1_BLOCK_BYTES..(b + 1) * Q5_1_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        dequantize_q5_block(
            qh,
            &blk[8..24],
            d,
            m,
            0,
            &mut output[b * Q5_1_BLOCK_SIZE..(b + 1) * Q5_1_BLOCK_SIZE],
        );
    }
}

/// Dequantize Q8_0 blocks (32 signed i8 elements + 1 scale per block).
pub fn dequantize_q8_0(packed: &[i8], scales: &[f32], output: &mut [f32]) {
    let block_size = Q8_0_BLOCK_SIZE;
    let num_blocks = (packed.len() / block_size)
        .min(scales.len())
        .min(output.len() / block_size);

    for b in 0..num_blocks {
        let scale = scales[b];
        let block_packed = &packed[b * block_size..(b + 1) * block_size];
        let out_block = &mut output[b * block_size..(b + 1) * block_size];

        for i in 0..block_size {
            out_block[i] = block_packed[i] as f32 * scale;
        }
    }
}

/// Dequantize raw GGML Q8_0 blocks (`[d: f16 (2B), qs: [i8; 32]]`, 34 bytes -> 32 elements).
pub fn dequantize_q8_0_blocks(raw: &[u8], output: &mut [f32]) {
    air_core::model::gguf_parser::dequantize_q8_0_blocks(raw, output);
}

/// Quantize `f32` values into Q8_0 (32 `i8` values + 1 scale per block).
/// Partial trailing blocks are zero-padded to 32 elements.
pub fn quantize_q8_0(input: &[f32]) -> (Vec<i8>, Vec<f32>) {
    if input.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let num_blocks = input.len().div_ceil(Q8_0_BLOCK_SIZE);
    let mut packed = Vec::with_capacity(num_blocks * Q8_0_BLOCK_SIZE);
    let mut scales = Vec::with_capacity(num_blocks);

    for chunk in input.chunks(Q8_0_BLOCK_SIZE) {
        let mut block = [0.0_f32; Q8_0_BLOCK_SIZE];
        block[..chunk.len()].copy_from_slice(chunk);

        let max_abs = block.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales.push(scale);

        for &val in &block {
            let q = if scale > 0.0 {
                (val * inv_scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            packed.push(q);
        }
    }

    (packed, scales)
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize GGML Q4_K superblocks (144 bytes -> 256 `f32` elements per superblock).
/// Layout per superblock: `[d: f16 (2B), dmin: f16 (2B), scales: [u8; 12], qs: [u8; 128]]`.
pub fn dequantize_q4_k(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q4_K_BLOCK_BYTES).min(output.len() / QK_K);

    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out_blk = &mut output[b * QK_K..(b + 1) * QK_K];

        let mut is = 0;
        let mut q_off = 0;
        let mut y_off = 0;
        for _ in 0..4 {
            let (sc1, m1_u8) = get_scale_min_k4(is, scales);
            let (sc2, m2_u8) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1_u8 as f32;
            let d2 = d * sc2 as f32;
            let m2 = dmin * m2_u8 as f32;

            for l in 0..32 {
                out_blk[y_off + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - m1;
            }
            for l in 0..32 {
                out_blk[y_off + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - m2;
            }

            q_off += 32;
            y_off += 64;
            is += 2;
        }
    }
}

/// Dequantize GGML Q6_K superblocks (210 bytes -> 256 `f32` elements per superblock).
/// Layout per superblock: `[ql: [u8; 128], qh: [u8; 64], scales: [i8; 16], d: f16 (2B)]`.
pub fn dequantize_q6_k(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q6_K_BLOCK_BYTES).min(output.len() / QK_K);

    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let out_blk = &mut output[b * QK_K..(b + 1) * QK_K];

        let mut ql_off = 0;
        let mut qh_off = 0;
        let mut sc_off = 0;
        let mut y_off = 0;

        for _ in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4)) as i8 - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4))
                    as i8
                    - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 =
                    ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4)) as i8 - 32;

                let s0 = scales[sc_off + is] as i8 as f32;
                let s2 = scales[sc_off + is + 2] as i8 as f32;
                let s4 = scales[sc_off + is + 4] as i8 as f32;
                let s6 = scales[sc_off + is + 6] as i8 as f32;

                out_blk[y_off + l] = d * s0 * q1 as f32;
                out_blk[y_off + l + 32] = d * s2 * q2 as f32;
                out_blk[y_off + l + 64] = d * s4 * q3 as f32;
                out_blk[y_off + l + 96] = d * s6 * q4 as f32;
            }
            y_off += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
}

/// Dequantize GGML Q2_K superblocks (84 bytes -> 256 `f32` elements per superblock).
/// Layout per superblock: `[scales: [u8; 16], qs: [u8; 64], d: f16 (2B), dmin: f16 (2B)]`.
pub fn dequantize_q2_k(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q2_K_BLOCK_BYTES).min(output.len() / QK_K);

    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16::from_le_bytes([blk[80], blk[81]]).to_f32();
        let dmin = f16::from_le_bytes([blk[82], blk[83]]).to_f32();
        let out_blk = &mut output[b * QK_K..(b + 1) * QK_K];

        let mut is = 0;
        let mut q_off = 0;
        let mut y_off = 0;
        for _ in 0..2 {
            let mut shift = 0;
            for _ in 0..4 {
                for half_q in [0usize, 16] {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0x0F) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        out_blk[y_off + l] =
                            dl * ((qs[q_off + half_q + l] >> shift) & 3) as f32 - ml;
                    }
                    y_off += 16;
                }
                shift += 2;
            }
            q_off += 32;
        }
    }
}

/// Dequantize GGML Q3_K superblocks (110 bytes -> 256 `f32` elements per superblock).
/// Layout per superblock: `[hmask: [u8; 32], qs: [u8; 64], scales: [u8; 12], d: f16 (2B)]`.
pub fn dequantize_q3_k(raw_blocks: &[u8], output: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let num_blocks = (raw_blocks.len() / Q3_K_BLOCK_BYTES).min(output.len() / QK_K);

    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q3_K_BLOCK_BYTES..(b + 1) * Q3_K_BLOCK_BYTES];
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let scales_raw = &blk[96..108];
        let d = f16::from_le_bytes([blk[108], blk[109]]).to_f32();
        let out_blk = &mut output[b * QK_K..(b + 1) * QK_K];

        let aux0 = u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]);
        let aux1 = u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]);
        let tmp =
            u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]);
        let words = [
            (aux0 & KMASK2) | ((tmp & KMASK1) << 4),
            (aux1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((aux0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((aux1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0u8; 16];
        for (i, w) in words.iter().enumerate() {
            scales[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut m: u8 = 1;
        let mut is = 0;
        let mut q_off = 0;
        let mut y_off = 0;
        for _ in 0..2 {
            let mut shift = 0;
            for _ in 0..4 {
                for half_off in [0usize, 16] {
                    let dl = d * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let q = ((qs[q_off + half_off + l] >> shift) & 3) as i32
                            - if (hm[half_off + l] & m) != 0 { 0 } else { 4 };
                        out_blk[y_off + l] = dl * q as f32;
                    }
                    y_off += 16;
                }
                shift += 2;
                m = m.wrapping_shl(1);
            }
            q_off += 32;
        }
    }
}

/// Dequantize GGML Q5_K superblocks (176 bytes -> 256 `f32` elements per superblock).
/// Layout per superblock: `[d: f16 (2B), dmin: f16 (2B), scales: [u8; 12], qh: [u8; 32], qs: [u8; 128]]`.
pub fn dequantize_q5_k(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q5_K_BLOCK_BYTES).min(output.len() / QK_K);

    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out_blk = &mut output[b * QK_K..(b + 1) * QK_K];

        let mut is = 0;
        let mut q_off = 0;
        let mut y_off = 0;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for _ in 0..4 {
            let (sc1, m1_u8) = get_scale_min_k4(is, scales);
            let (sc2, m2_u8) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1_u8 as f32;
            let d2 = d * sc2 as f32;
            let m2 = dmin * m2_u8 as f32;

            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out_blk[y_off + l] = d1 * ((qs[q_off + l] & 0x0F) + h1) as f32 - m1;
                out_blk[y_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) + h2) as f32 - m2;
            }

            q_off += 32;
            y_off += 64;
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
}

/// Dequantize GGML Q8_K superblocks (292 bytes -> 256 `f32` elements per superblock).
/// Layout per superblock: `[d: f32 (4B), qs: [i8; 256], bsums: [i16; 16]]`.
pub fn dequantize_q8_k(raw_blocks: &[u8], output: &mut [f32]) {
    let num_blocks = (raw_blocks.len() / Q8_K_BLOCK_BYTES).min(output.len() / QK_K);

    for b in 0..num_blocks {
        let blk = &raw_blocks[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let out_blk = &mut output[b * QK_K..(b + 1) * QK_K];
        for (dst, &q) in out_blk.iter_mut().zip(&blk[4..260]) {
            *dst = d * (q as i8) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raw_q4_0_q4_1_q8_0_blocks() {
        let mut q40 = [0u8; Q4_0_BLOCK_BYTES];
        q40[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 0..16 {
            q40[2 + i] = 9 | (6 << 4); // (9-8)=+1, (6-8)=-2
        }
        let mut out = [0.0_f32; 32];
        dequantize_q4_0_blocks(&q40, &mut out);
        assert!((out[0] - 0.5).abs() < 1e-4);
        assert!((out[16] - (-1.0)).abs() < 1e-4);

        let mut q41 = [0u8; Q4_1_BLOCK_BYTES];
        q41[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q41[2..4].copy_from_slice(&f16::from_f32(-1.0).to_le_bytes());
        for i in 0..16 {
            q41[4 + i] = 4 | (10 << 4);
        }
        dequantize_q4_1_blocks(&q41, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-4); // 4 * 0.5 - 1.0
        assert!((out[16] - 4.0).abs() < 1e-4); // 10 * 0.5 - 1.0

        let mut q80 = [0u8; Q8_0_BLOCK_BYTES];
        q80[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        for i in 0..32 {
            q80[2 + i] = ((i as i8) - 16) as u8;
        }
        dequantize_q8_0_blocks(&q80, &mut out);
        assert!((out[0] - (-4.0)).abs() < 1e-4);
        assert!((out[20] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_q5_0_and_q5_1() {
        let mut q50 = [0u8; Q5_0_BLOCK_BYTES];
        q50[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        // qh: bit 0 = 1 (for j=0 low => +16), bit 16 = 0 (for j=0 high => +0)
        // bit 1 = 0 (for j=1 low => +0), bit 17 = 1 (for j=1 high => +16)
        let qh: u32 = (1 << 0) | (1 << 17);
        q50[2..6].copy_from_slice(&qh.to_le_bytes());
        q50[6] = 2 | (3 << 4); // j=0: x0 = (2|16)-16 = +2, x1 = (3|0)-16 = -13
        q50[7] = 5 | (1 << 4); // j=1: x0 = (5|0)-16 = -11, x1 = (1|16)-16 = +1
        let mut out = [0.0_f32; Q5_0_BLOCK_SIZE];
        dequantize_q5_0(&q50, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[16] - (-6.5)).abs() < 1e-5);
        assert!((out[1] - (-5.5)).abs() < 1e-5);
        assert!((out[17] - 0.5).abs() < 1e-5);

        let mut q51 = [0u8; Q5_1_BLOCK_BYTES];
        q51[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q51[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q51[4..8].copy_from_slice(&qh.to_le_bytes());
        q51[8] = 2 | (3 << 4); // j=0: x0 = 18 -> 18*0.5+1=10.0, x1 = 3 -> 3*0.5+1=2.5
        dequantize_q5_1(&q51, &mut out);
        assert!((out[0] - 10.0).abs() < 1e-5);
        assert!((out[16] - 2.5).abs() < 1e-5);
    }

    #[test]
    fn test_q2_k_q3_k_q5_k_q8_k() {
        // Q2_K: scales[is] = (min_nibble << 4) | scale_nibble
        let mut q2k = [0u8; Q2_K_BLOCK_BYTES];
        q2k[80..82].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q2k[82..84].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        for (is, slot) in q2k.iter_mut().enumerate().take(16) {
            *slot = (is as u8 & 0x0F) | (((is as u8 + 1) & 0x0F) << 4);
        }
        // qs: fill with 0b11_10_01_00 = 0xE4 => shifts 0,2,4,6 yield 0,1,2,3
        for b in &mut q2k[16..80] {
            *b = 0xE4;
        }
        let mut out = [0.0_f32; QK_K];
        dequantize_q2_k(&q2k, &mut out);
        // is=0: scale=0, min=1 => 0 - 0.25*1 = -0.25
        assert!((out[0] - (-0.25)).abs() < 1e-5);
        // is=2 (n=0, j=1, shift=2 => q=1): scale=2, min=3 => 0.5*2*1 - 0.25*3 = 0.25
        assert!((out[32] - 0.25).abs() < 1e-5);
        // is=15 (n=1, j=3, shift=6 => q=3): scale=15, min=0 => 0.5*15*3 - 0 = 22.5
        assert!((out[240] - 22.5).abs() < 1e-5);

        // Q3_K: 6-bit scales unpacked -> set scales_raw[0..12] so all 16 scales = 33 (33-32 = +1)
        // scale 33 = 0x21: low4 = 1 (0x11111111 in aux0/aux1), high2 = 2 (0xAAAAAAAA in tmp)
        let mut q3k = [0u8; Q3_K_BLOCK_BYTES];
        q3k[108..110].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q3k[96..104].fill(0x11);
        q3k[104..108].fill(0xAA);
        // hmask[0] = 0x01 (bit 0 set => +0 for first 16 elements of n=0,j=0; bit 4 clear => -4 for n=128,j=0)
        q3k[0] = 0x01;
        q3k[32] = 0x02; // shift 0 => q=2 -> with hm bit0=1 => 2 * 0.5 * 1 = 1.0
        q3k[64] = 0x03; // n=128, j=0, shift 0 => q=3 -> with hm bit4=0 => (3 - 4) * 0.5 * 1 = -0.5
        dequantize_q3_k(&q3k, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[128] - (-0.5)).abs() < 1e-5);

        // Q5_K: d=0.5, dmin=0.25, sc[0]=2, mn[0]=1, qh[0]=0x03 (bits 0 and 1 set => +16 for both halves)
        let mut q5k = [0u8; Q5_K_BLOCK_BYTES];
        q5k[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q5k[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        q5k[4] = 2; // sc[0] = 2
        q5k[8] = 1; // mn[0] = 1
        q5k[5] = 4; // sc[1] = 4
        q5k[9] = 2; // mn[1] = 2
        q5k[16] = 0x03; // qh[0]: u1(1) and u2(2) set
        q5k[48] = 0x53; // qs[0]: low=3 (+16=19), high=5 (+16=21)
        dequantize_q5_k(&q5k, &mut out);
        assert!((out[0] - (0.5 * 2.0 * 19.0 - 0.25 * 1.0)).abs() < 1e-4);
        assert!((out[32] - (0.5 * 4.0 * 21.0 - 0.25 * 2.0)).abs() < 1e-4);

        // Q8_K: d = 0.25 (f32), qs[i] = i as i8 (for i=0..127) or -128..
        let mut q8k = [0u8; Q8_K_BLOCK_BYTES];
        q8k[0..4].copy_from_slice(&0.25_f32.to_le_bytes());
        q8k[4] = (-12_i8) as u8;
        q8k[259] = 40_i8 as u8;
        dequantize_q8_k(&q8k, &mut out);
        assert!((out[0] - (-3.0)).abs() < 1e-6);
        assert!((out[255] - 10.0).abs() < 1e-6);
    }
}
