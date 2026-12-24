pub mod affine_block;
pub mod catalog;
pub mod codebook;
pub mod format_map;
pub mod fp_microscale;
pub mod outlier;
pub mod sparse;
pub mod subbit;

pub use affine_block::*;
pub use catalog::*;
pub use codebook::*;
pub use format_map::*;
pub use fp_microscale::*;
pub use outlier::*;
pub use sparse::*;
pub use subbit::*;

use air_core::error::{AirError, Result};
use air_core::types::DType;
use half::{bf16, f16};

fn check_exact_bytes(raw_len: usize, expected: usize, dtype: DType) -> Result<()> {
    if raw_len != expected {
        return Err(AirError::Quantization(format!(
            "GGUF {dtype:?} buffer length {raw_len} != expected {expected}"
        )));
    }
    Ok(())
}

fn dequantize_blocks(
    dtype: DType,
    raw_bytes: &[u8],
    n_elem: usize,
    block_elems: usize,
    block_bytes: usize,
    decode: fn(&[u8], &mut [f32]),
) -> Result<Vec<f32>> {
    if !n_elem.is_multiple_of(block_elems) {
        return Err(AirError::Quantization(format!(
            "GGUF {dtype:?} element count {n_elem} not divisible by block size {block_elems}"
        )));
    }
    let expected = (n_elem / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| AirError::Quantization(format!("GGUF {dtype:?} byte size overflow")))?;
    check_exact_bytes(raw_bytes.len(), expected, dtype)?;
    let mut out = vec![0.0_f32; n_elem];
    decode(raw_bytes, &mut out);
    Ok(out)
}

fn dequantize_interleaved_mxfp(
    dtype: DType,
    raw_bytes: &[u8],
    n_elem: usize,
    block_elems: usize,
    block_bytes: usize,
    decode: fn(&[u8], &[u8], &mut [f32]),
) -> Result<Vec<f32>> {
    if !n_elem.is_multiple_of(block_elems) {
        return Err(AirError::Quantization(format!(
            "GGUF {dtype:?} element count {n_elem} not divisible by block size {block_elems}"
        )));
    }
    let expected = (n_elem / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| AirError::Quantization(format!("GGUF {dtype:?} byte size overflow")))?;
    check_exact_bytes(raw_bytes.len(), expected, dtype)?;
    let mut out = vec![0.0_f32; n_elem];
    for (blk, out_blk) in raw_bytes
        .chunks_exact(block_bytes)
        .zip(out.chunks_exact_mut(block_elems))
    {
        decode(&blk[1..], &blk[0..1], out_blk);
    }
    Ok(out)
}

/// Dequantizes a GGUF tensor payload to `Vec<f32>` using `air-uqe` block codecs with strict bounds validation.
pub fn dequantize_gguf_tensor(dtype: DType, raw_bytes: &[u8], n_elem: usize) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            let expected = n_elem
                .checked_mul(4)
                .ok_or_else(|| AirError::Quantization("GGUF F32 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        DType::F16 => {
            let expected = n_elem
                .checked_mul(2)
                .ok_or_else(|| AirError::Quantization("GGUF F16 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect())
        }
        DType::BF16 => {
            let expected = n_elem
                .checked_mul(2)
                .ok_or_else(|| AirError::Quantization("GGUF BF16 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect())
        }
        DType::F64 => {
            let expected = n_elem
                .checked_mul(8)
                .ok_or_else(|| AirError::Quantization("GGUF F64 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c) as f32)
                .collect())
        }
        DType::I64 => {
            let expected = n_elem
                .checked_mul(8)
                .ok_or_else(|| AirError::Quantization("GGUF I64 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c) as f32)
                .collect())
        }
        DType::I32 => {
            let expected = n_elem
                .checked_mul(4)
                .ok_or_else(|| AirError::Quantization("GGUF I32 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c) as f32)
                .collect())
        }
        DType::I16 => {
            let expected = n_elem
                .checked_mul(2)
                .ok_or_else(|| AirError::Quantization("GGUF I16 byte size overflow".into()))?;
            check_exact_bytes(raw_bytes.len(), expected, dtype)?;
            Ok(raw_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c) as f32)
                .collect())
        }
        DType::I8 => {
            check_exact_bytes(raw_bytes.len(), n_elem, dtype)?;
            Ok(raw_bytes.iter().map(|&b| (b as i8) as f32).collect())
        }
        DType::U8 => {
            check_exact_bytes(raw_bytes.len(), n_elem, dtype)?;
            Ok(raw_bytes.iter().map(|&b| b as f32).collect())
        }
        DType::FP8_E4M3 => {
            check_exact_bytes(raw_bytes.len(), n_elem, dtype)?;
            let mut out = vec![0.0_f32; n_elem];
            FpMicroscaleQuantizer::dequantize_fp8_e4m3(raw_bytes, 1.0, &mut out);
            Ok(out)
        }
        DType::FP8_E5M2 => {
            check_exact_bytes(raw_bytes.len(), n_elem, dtype)?;
            let mut out = vec![0.0_f32; n_elem];
            FpMicroscaleQuantizer::dequantize_fp8_e5m2(raw_bytes, 1.0, &mut out);
            Ok(out)
        }
        DType::Q4_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            Q4_0_BLOCK_SIZE,
            Q4_0_BLOCK_BYTES,
            dequantize_q4_0_blocks,
        ),
        DType::Q4_1 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            Q4_1_BLOCK_SIZE,
            Q4_1_BLOCK_BYTES,
            dequantize_q4_1_blocks,
        ),
        DType::Q5_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            Q5_0_BLOCK_SIZE,
            Q5_0_BLOCK_BYTES,
            dequantize_q5_0,
        ),
        DType::Q5_1 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            Q5_1_BLOCK_SIZE,
            Q5_1_BLOCK_BYTES,
            dequantize_q5_1,
        ),
        DType::Q8_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            Q8_0_BLOCK_SIZE,
            Q8_0_BLOCK_BYTES,
            dequantize_q8_0_blocks,
        ),
        DType::Q2_K => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            QK_K,
            Q2_K_BLOCK_BYTES,
            dequantize_q2_k,
        ),
        DType::Q3_K_S | DType::Q3_K_M | DType::Q3_K_L => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            QK_K,
            Q3_K_BLOCK_BYTES,
            dequantize_q3_k,
        ),
        DType::Q4_K_S | DType::Q4_K_M | DType::Q4_K_L => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            QK_K,
            Q4_K_BLOCK_BYTES,
            dequantize_q4_k,
        ),
        DType::Q5_K_S | DType::Q5_K_M | DType::Q5_K_L => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            QK_K,
            Q5_K_BLOCK_BYTES,
            dequantize_q5_k,
        ),
        DType::Q6_K => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            QK_K,
            Q6_K_BLOCK_BYTES,
            dequantize_q6_k,
        ),
        DType::Q8_K => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            QK_K,
            Q8_K_BLOCK_BYTES,
            dequantize_q8_k,
        ),
        DType::IQ4_NL => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            IQ4_NL_BLOCK_SIZE,
            IQ4_NL_BLOCK_BYTES,
            dequantize_iq4_nl_blocks,
        ),
        DType::IQ4_XS => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            IQ4_XS_BLOCK_SIZE,
            IQ4_XS_BLOCK_BYTES,
            dequantize_iq4_xs,
        ),
        DType::IQ2_XXS => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            IQ2_XXS_BLOCK_SIZE,
            IQ2_XXS_BLOCK_BYTES,
            dequantize_iq2_xxs,
        ),
        DType::IQ1_S => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            IQ1_S_BLOCK_SIZE,
            IQ1_S_BLOCK_BYTES,
            dequantize_iq1_s,
        ),
        DType::IQ1_M => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            IQ1_M_BLOCK_SIZE,
            IQ1_M_BLOCK_BYTES,
            dequantize_iq1_m,
        ),
        DType::IQ3_XXS => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            IQ3_XXS_BLOCK_SIZE,
            IQ3_XXS_BLOCK_BYTES,
            dequantize_iq3_xxs,
        ),
        DType::Q1_0 | DType::Q1_0_g128 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            Q1_0_BLOCK_SIZE,
            Q1_0_G128_BLOCK_BYTES,
            dequantize_q1_0_g128,
        ),
        DType::PTQ1_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            PTQ1_0_BLOCK_SIZE,
            PTQ1_0_BLOCK_BYTES,
            dequantize_ptq1_0,
        ),
        DType::PQ2_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            PQ2_0_BLOCK_SIZE,
            PQ2_0_BLOCK_BYTES,
            dequantize_pq2_0,
        ),
        DType::TQ1_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            TQ1_0_BLOCK_SIZE,
            TQ1_0_BLOCK_BYTES,
            dequantize_tq1_0,
        ),
        DType::TQ2_0 => dequantize_blocks(
            dtype,
            raw_bytes,
            n_elem,
            TQ2_0_BLOCK_SIZE,
            TQ2_0_BLOCK_BYTES,
            dequantize_tq2_0,
        ),
        DType::MXFP4 => dequantize_interleaved_mxfp(
            dtype,
            raw_bytes,
            n_elem,
            MXFP4_BLOCK_SIZE,
            17,
            FpMicroscaleQuantizer::dequantize_mxfp4,
        ),
        DType::MXFP6 => dequantize_interleaved_mxfp(
            dtype,
            raw_bytes,
            n_elem,
            MXFP6_BLOCK_SIZE,
            25,
            FpMicroscaleQuantizer::dequantize_mxfp6_e3m2,
        ),
        DType::MXFP8 => dequantize_interleaved_mxfp(
            dtype,
            raw_bytes,
            n_elem,
            MXFP8_BLOCK_SIZE,
            33,
            FpMicroscaleQuantizer::dequantize_mxfp8_e4m3,
        ),
        other => Err(AirError::Quantization(format!(
            "unsupported GGUF dtype {other:?} for dequantization"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dequantize_gguf_tensor_dispatch_and_bounds() {
        // Q4_1: 32 elems -> 20B
        let mut q41 = [0u8; Q4_1_BLOCK_BYTES];
        q41[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q41[2..4].copy_from_slice(&f16::from_f32(-1.0).to_le_bytes());
        q41[4..20].fill(4 | (10 << 4));
        let out = dequantize_gguf_tensor(DType::Q4_1, &q41, 32).unwrap();
        assert!((out[0] - 1.0).abs() < 1e-4);
        assert!((out[16] - 4.0).abs() < 1e-4);

        // Truncated buffer rejected cleanly
        assert!(dequantize_gguf_tensor(DType::Q4_1, &q41[..19], 32).is_err());
        // Non-divisible element count rejected cleanly
        assert!(dequantize_gguf_tensor(DType::Q4_1, &q41, 31).is_err());

        // MXFP4 interleaved: [e=128 (scale=2.0), 16B packed 0x97 (low=7->6.0, high=9->-0.5)]
        let mut mxfp4 = [0u8; 17];
        mxfp4[0] = 128;
        mxfp4[1..17].fill(0x97);
        let mxfp4_out = dequantize_gguf_tensor(DType::MXFP4, &mxfp4, 32).unwrap();
        assert!((mxfp4_out[0] - 12.0).abs() < 1e-5);
        assert!((mxfp4_out[16] - (-1.0)).abs() < 1e-5);

        // Q1_0_g128 roundtrip via dequantize_gguf_tensor
        let input: Vec<f32> = (0..128)
            .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
            .collect();
        let q1 = quantize_q1_0_g128(&input);
        let q1_out = dequantize_gguf_tensor(DType::Q1_0_g128, &q1, 128).unwrap();
        assert_eq!(q1_out, input);

        // FP8 E4M3 / E5M2
        let fp8_out = dequantize_gguf_tensor(DType::FP8_E4M3, &[0x38, 0xB8], 2).unwrap();
        assert_eq!(fp8_out, vec![1.0, -1.0]);
        let fp8_e5_out = dequantize_gguf_tensor(DType::FP8_E5M2, &[0x3C, 0xBC], 2).unwrap();
        assert_eq!(fp8_e5_out, vec![1.0, -1.0]);

        // MXFP8 interleaved: [e=128 (2.0), 32x 0x38 (+1.0)] => +2.0
        let mut mxfp8 = [0x38u8; 33];
        mxfp8[0] = 128;
        assert!(dequantize_gguf_tensor(DType::MXFP8, &mxfp8, 32)
            .unwrap()
            .iter()
            .all(|&v| (v - 2.0).abs() < 1e-6));

        // MXFP6 interleaved + IQ / K-quant / PTQ / PQ2 dispatch smoke checks
        assert_eq!(
            dequantize_gguf_tensor(DType::MXFP6, &[0u8; 25], 32)
                .unwrap()
                .len(),
            32
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::IQ4_NL, &[0u8; 18], 32)
                .unwrap()
                .len(),
            32
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::IQ4_XS, &[0u8; 136], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::IQ2_XXS, &[0u8; 66], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::IQ1_S, &[0u8; 50], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::IQ3_XXS, &[0u8; 98], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::PTQ1_0, &[0u8; 28], 128)
                .unwrap()
                .len(),
            128
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::PQ2_0, &[0u8; 34], 128)
                .unwrap()
                .len(),
            128
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::Q2_K, &[0u8; 84], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::Q3_K_S, &[0u8; 110], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::Q4_K_M, &[0u8; 144], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::Q5_K_M, &[0u8; 176], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::Q6_K, &[0u8; 210], 256)
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            dequantize_gguf_tensor(DType::Q8_K, &[0u8; 292], 256)
                .unwrap()
                .len(),
            256
        );
        assert!(dequantize_gguf_tensor(DType::NF4, &[0u8; 16], 32).is_err());
    }
}
