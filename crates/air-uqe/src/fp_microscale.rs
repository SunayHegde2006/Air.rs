pub const MXFP4_BLOCK_SIZE: usize = 32;
pub const NVFP4_BLOCK_SIZE: usize = 16;
pub const MXFP8_BLOCK_SIZE: usize = 32;
pub const MXFP6_BLOCK_SIZE: usize = 32;

/// E2M1 4-bit floating-point value lookup table (sign, exp2 bias=1, mant1).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub struct FpMicroscaleQuantizer;

impl FpMicroscaleQuantizer {
    /// Decode a single IEEE/OFP8 E4M3FN byte (`sign:1 | exp:4 (bias=7) | mant:3`, NaN at `0x7F`/`0xFF`).
    #[inline]
    pub fn decode_fp8_e4m3_byte(byte: u8) -> f32 {
        air_core::model::safetensors::decode_fp8_e4m3_byte(byte)
    }

    /// Decode a single IEEE/OFP8 E5M2 byte (`sign:1 | exp:5 (bias=15) | mant:2`).
    #[inline]
    pub fn decode_fp8_e5m2_byte(byte: u8) -> f32 {
        air_core::model::safetensors::decode_fp8_e5m2_byte(byte)
    }

    /// Decode a single 6-bit OCP MX E3M2 value (`sign:1 | exp:3 (bias=3) | mant:2`, no Inf/NaN).
    #[inline]
    pub fn decode_fp6_e3m2_bits(bits: u8) -> f32 {
        let b = bits & 0x3F;
        let sign = if (b & 0x20) != 0 { -1.0_f32 } else { 1.0_f32 };
        let exp_bits = (b >> 2) & 0x07;
        let mant_bits = b & 0x03;
        if exp_bits == 0 {
            sign * (mant_bits as f32 / 4.0) * 2.0_f32.powi(-2)
        } else {
            sign * (1.0 + mant_bits as f32 / 4.0) * 2.0_f32.powi(exp_bits as i32 - 3)
        }
    }

    /// Dequantize IEEE/OFP8 E4M3FN bytes (`sign:1 | exp:4 (bias=7) | mant:3`, NaN at `0x7F`/`0xFF`).
    pub fn dequantize_fp8_e4m3(packed: &[u8], scale: f32, output: &mut [f32]) {
        let len = packed.len().min(output.len());
        for (dst, &byte) in output[..len].iter_mut().zip(&packed[..len]) {
            *dst = Self::decode_fp8_e4m3_byte(byte) * scale;
        }
    }

    /// Dequantize IEEE/OFP8 E5M2 bytes (`sign:1 | exp:5 (bias=15) | mant:2`).
    pub fn dequantize_fp8_e5m2(packed: &[u8], scale: f32, output: &mut [f32]) {
        let len = packed.len().min(output.len());
        for (dst, &byte) in output[..len].iter_mut().zip(&packed[..len]) {
            *dst = Self::decode_fp8_e5m2_byte(byte) * scale;
        }
    }

    /// Decode an OCP MX UE8M0 scale byte (`2^(byte - 127)`, `0xFF => NaN`).
    #[inline]
    pub fn decode_ue8m0(scale_byte: u8) -> f32 {
        if scale_byte == 0xFF {
            f32::NAN
        } else {
            2.0_f32.powi(scale_byte as i32 - 127)
        }
    }

    /// Dequantize OCP MXFP4 blocks (32 E2M1 nibbles in 16 bytes + 1 UE8M0 scale byte per block).
    pub fn dequantize_mxfp4(packed: &[u8], block_scales_ue8m0: &[u8], output: &mut [f32]) {
        let num_blocks = (packed.len() / 16)
            .min(block_scales_ue8m0.len())
            .min(output.len() / MXFP4_BLOCK_SIZE);

        for b in 0..num_blocks {
            let scale = Self::decode_ue8m0(block_scales_ue8m0[b]);
            let block_packed = &packed[b * 16..(b + 1) * 16];
            let out_block = &mut output[b * MXFP4_BLOCK_SIZE..(b + 1) * MXFP4_BLOCK_SIZE];

            for i in 0..16 {
                let byte = block_packed[i];
                out_block[i] = E2M1_LUT[(byte & 0x0F) as usize] * scale;
                out_block[i + 16] = E2M1_LUT[((byte >> 4) & 0x0F) as usize] * scale;
            }
        }
    }

    /// Dequantize NVIDIA Blackwell NVFP4 blocks (16 E2M1 nibbles in 8 bytes + 1 E4M3FN local scale + global scale).
    /// Standard nibble packing: element `2 * i` in low nibble, element `2 * i + 1` in high nibble.
    pub fn dequantize_nvfp4(
        packed: &[u8],
        local_scales_e4m3: &[u8],
        global_scale: f32,
        output: &mut [f32],
    ) {
        let num_blocks = (packed.len() / 8)
            .min(local_scales_e4m3.len())
            .min(output.len() / NVFP4_BLOCK_SIZE);

        for b in 0..num_blocks {
            let scale = Self::decode_fp8_e4m3_byte(local_scales_e4m3[b]) * global_scale;
            let block_packed = &packed[b * 8..(b + 1) * 8];
            let out_block = &mut output[b * NVFP4_BLOCK_SIZE..(b + 1) * NVFP4_BLOCK_SIZE];

            for i in 0..8 {
                let byte = block_packed[i];
                out_block[2 * i] = E2M1_LUT[(byte & 0x0F) as usize] * scale;
                out_block[2 * i + 1] = E2M1_LUT[((byte >> 4) & 0x0F) as usize] * scale;
            }
        }
    }

    fn dequantize_mxfp8(
        packed: &[u8],
        block_scales_ue8m0: &[u8],
        output: &mut [f32],
        decode: fn(u8) -> f32,
    ) {
        let num_blocks = (packed.len() / MXFP8_BLOCK_SIZE)
            .min(block_scales_ue8m0.len())
            .min(output.len() / MXFP8_BLOCK_SIZE);

        for b in 0..num_blocks {
            let scale = Self::decode_ue8m0(block_scales_ue8m0[b]);
            let block_packed = &packed[b * MXFP8_BLOCK_SIZE..(b + 1) * MXFP8_BLOCK_SIZE];
            let out_block = &mut output[b * MXFP8_BLOCK_SIZE..(b + 1) * MXFP8_BLOCK_SIZE];

            for (dst, &byte) in out_block.iter_mut().zip(block_packed) {
                *dst = decode(byte) * scale;
            }
        }
    }

    /// Dequantize OCP MXFP8 E4M3 blocks (32 E4M3FN bytes + 1 UE8M0 scale byte per block).
    pub fn dequantize_mxfp8_e4m3(packed: &[u8], block_scales_ue8m0: &[u8], output: &mut [f32]) {
        Self::dequantize_mxfp8(
            packed,
            block_scales_ue8m0,
            output,
            Self::decode_fp8_e4m3_byte,
        );
    }

    /// Dequantize OCP MXFP8 E5M2 blocks (32 E5M2 bytes + 1 UE8M0 scale byte per block).
    pub fn dequantize_mxfp8_e5m2(packed: &[u8], block_scales_ue8m0: &[u8], output: &mut [f32]) {
        Self::dequantize_mxfp8(
            packed,
            block_scales_ue8m0,
            output,
            Self::decode_fp8_e5m2_byte,
        );
    }

    /// Dequantize OCP MXFP6 E3M2 blocks (24 packed bytes = 32 x 6-bit E3M2 values + 1 UE8M0 scale byte).
    pub fn dequantize_mxfp6_e3m2(packed: &[u8], block_scales_ue8m0: &[u8], output: &mut [f32]) {
        let num_blocks = (packed.len() / 24)
            .min(block_scales_ue8m0.len())
            .min(output.len() / MXFP6_BLOCK_SIZE);

        for b in 0..num_blocks {
            let scale = Self::decode_ue8m0(block_scales_ue8m0[b]);
            let block_packed = &packed[b * 24..(b + 1) * 24];
            let out_block = &mut output[b * MXFP6_BLOCK_SIZE..(b + 1) * MXFP6_BLOCK_SIZE];

            for (c, &chunk) in block_packed.as_chunks::<3>().0.iter().enumerate() {
                let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]);
                for k in 0..4 {
                    let bits = ((w >> (k * 6)) & 0x3F) as u8;
                    out_block[c * 4 + k] = Self::decode_fp6_e3m2_bits(bits) * scale;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nvfp4_even_odd_nibbles_and_scales() {
        // 1 block = 16 elements in 8 bytes: low=0x07 (+6.0), high=0x0D (-3.0) => 0xD7
        // local_scale = 0x40 (exp=8, mant=0 => 2.0), global_scale = 0.25 => effective scale = 0.5
        let packed = [0xD7u8; 8];
        let mut out = [0.0_f32; NVFP4_BLOCK_SIZE];
        FpMicroscaleQuantizer::dequantize_nvfp4(&packed, &[0x40], 0.25, &mut out);
        for i in 0..8 {
            assert!((out[2 * i] - 3.0).abs() < 1e-6);
            assert!((out[2 * i + 1] - (-1.5)).abs() < 1e-6);
        }
    }

    #[test]
    fn test_mxfp8_e4m3_and_e5m2() {
        // UE8M0 = 128 => 2^(128-127) = 2.0; E4M3 0x38 = 1.0, E5M2 0x3C = 1.0
        let packed_e4m3 = [0x38u8; MXFP8_BLOCK_SIZE];
        let mut out = [0.0_f32; MXFP8_BLOCK_SIZE];
        FpMicroscaleQuantizer::dequantize_mxfp8_e4m3(&packed_e4m3, &[128], &mut out);
        assert!(out.iter().all(|&v| (v - 2.0).abs() < 1e-6));

        let packed_e5m2 = [0xBCu8; MXFP8_BLOCK_SIZE]; // -1.0
        FpMicroscaleQuantizer::dequantize_mxfp8_e5m2(&packed_e5m2, &[126], &mut out); // scale 0.5
        assert!(out.iter().all(|&v| (v + 0.5).abs() < 1e-6));
    }

    #[test]
    fn test_mxfp6_e3m2_packing_and_values() {
        // Test E3M2 encodings:
        // 0b0_011_00 = 0x0C => 1.0
        // 0b1_100_10 = 0x32 => -(1 + 2/4) * 2^(4-3) = -1.5 * 2 = -3.0
        // 0b0_000_01 = 0x01 => subnormal 0.25 * 2^-2 = 0.0625
        // 0b0_111_11 = 0x1F => max normal 1.75 * 2^4 = 28.0
        let vals: [u8; 4] = [0x0C, 0x32, 0x01, 0x1F];
        let w = (vals[0] as u32)
            | ((vals[1] as u32) << 6)
            | ((vals[2] as u32) << 12)
            | ((vals[3] as u32) << 18);
        let bytes = w.to_le_bytes();
        let mut packed = [0u8; 24];
        for c in 0..8 {
            packed[c * 3..c * 3 + 3].copy_from_slice(&bytes[0..3]);
        }
        let mut out = [0.0_f32; MXFP6_BLOCK_SIZE];
        FpMicroscaleQuantizer::dequantize_mxfp6_e3m2(&packed, &[128], &mut out); // scale = 2.0
        for c in 0..8 {
            assert!((out[c * 4] - 2.0).abs() < 1e-6);
            assert!((out[c * 4 + 1] - (-6.0)).abs() < 1e-6);
            assert!((out[c * 4 + 2] - 0.125).abs() < 1e-6);
            assert!((out[c * 4 + 3] - 56.0).abs() < 1e-6);
        }
    }
}
