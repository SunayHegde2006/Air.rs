use air_core::types::DType;
use air_uqe::affine_block::{
    dequantize_q2_k, dequantize_q3_k, dequantize_q4_0, dequantize_q4_1, dequantize_q4_k,
    dequantize_q5_0, dequantize_q5_1, dequantize_q5_k, dequantize_q6_k, dequantize_q8_0,
    dequantize_q8_k, quantize_q4_0, quantize_q8_0, Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q5_1_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
    Q8_K_BLOCK_BYTES, QK_K,
};
use air_uqe::codebook::{
    CodebookQuantizer, IQ1_S_BLOCK_BYTES, IQ1_S_BLOCK_SIZE, IQ2_XXS_BLOCK_BYTES,
    IQ2_XXS_BLOCK_SIZE, IQ3_XXS_BLOCK_BYTES, IQ3_XXS_BLOCK_SIZE, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL,
};
use air_uqe::dequantize_gguf_tensor;
use air_uqe::format_map::{map_format, FamilyId};
use air_uqe::fp_microscale::{
    FpMicroscaleQuantizer, MXFP6_BLOCK_SIZE, MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE,
};
use air_uqe::outlier::OutlierSplitQuantizer;
use air_uqe::sparse::SparseQuantizer;
use air_uqe::subbit::{
    dequantize_pq2_0, dequantize_ptq1_0, dequantize_q1_0_g128, quantize_ptq1_0, quantize_q1_0_g128,
    SubBitQuantizer, NF4_LUT, PQ2_0_BLOCK_BYTES, PQ2_0_BLOCK_SIZE, PTQ1_0_BLOCK_BYTES,
    PTQ1_0_BLOCK_SIZE, Q1_0_BLOCK_SIZE, Q1_0_G128_BLOCK_BYTES,
};
use half::f16;

#[test]
fn test_format_mapping_and_family_ids() {
    assert_eq!(map_format("Q4_0"), FamilyId::F1);
    assert_eq!(map_format("Q4_K_M"), FamilyId::F1);
    assert_eq!(map_format("Q6_K"), FamilyId::F1);
    assert_eq!(map_format("IQ2_XXS"), FamilyId::F2);
    assert_eq!(map_format("IQ4_XS"), FamilyId::F2);
    assert_eq!(map_format("FP8-E4M3"), FamilyId::F3);
    assert_eq!(map_format("MXFP4"), FamilyId::F3);
    assert_eq!(map_format("W4A16-AWQ"), FamilyId::F4);
    assert_eq!(map_format("BitNet-b1.58"), FamilyId::F5);
    assert_eq!(map_format("NF4"), FamilyId::F5);
    assert_eq!(map_format("EXL2"), FamilyId::F6);
}

#[test]
fn test_q4_0_quantize_dequantize_roundtrip() {
    let input: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.125).collect();
    let (packed, scales) = quantize_q4_0(&input);
    assert_eq!(packed.len(), 32);
    assert_eq!(scales.len(), 2);

    let mut out = vec![0.0_f32; 64];
    dequantize_q4_0(&packed, &scales, &mut out);

    for (i, (&orig, &rec)) in input.iter().zip(out.iter()).enumerate() {
        let block_scale = scales[i / 32];
        assert!(
            (orig - rec).abs() <= block_scale * 0.5 + 1e-5,
            "Q4_0 mismatch at {i}: orig={orig}, rec={rec}, scale={block_scale}"
        );
    }
}

#[test]
fn test_q4_1_dequantize() {
    let mut packed = [0u8; 16];
    for (i, byte) in packed.iter_mut().enumerate() {
        // low nibble = i (0..15), high nibble = 15 - i
        *byte = (i as u8) | (((15 - i) as u8) << 4);
    }
    let scales = [0.5_f32];
    let mins = [-2.0_f32];
    let mut out = vec![0.0_f32; 32];
    dequantize_q4_1(&packed, &scales, &mins, &mut out);

    for i in 0..16 {
        assert!((out[i] - (i as f32 * 0.5 - 2.0)).abs() < 1e-6);
        assert!((out[i + 16] - ((15 - i) as f32 * 0.5 - 2.0)).abs() < 1e-6);
    }
}

#[test]
fn test_q8_0_quantize_dequantize_roundtrip() {
    let input: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.37).collect();
    let (packed, scales) = quantize_q8_0(&input);
    assert_eq!(packed.len(), 64);
    assert_eq!(scales.len(), 2);

    let mut out = vec![0.0_f32; 64];
    dequantize_q8_0(&packed, &scales, &mut out);

    for (i, (&orig, &rec)) in input.iter().zip(out.iter()).enumerate() {
        let block_scale = scales[i / 32];
        assert!(
            (orig - rec).abs() <= block_scale * 0.5 + 1e-5,
            "Q8_0 mismatch at {i}: orig={orig}, rec={rec}"
        );
    }
}

#[test]
fn test_q4_k_superblock_dequantize_6bit_scales_mins() {
    let mut raw = [0u8; Q4_K_BLOCK_BYTES];
    let d = f16::from_f32(0.5);
    let dmin = f16::from_f32(0.25);
    raw[0..2].copy_from_slice(&d.to_le_bytes());
    raw[2..4].copy_from_slice(&dmin.to_le_bytes());

    // Set 8 6-bit scales sc[0..8] and 8 6-bit mins mn[0..8]
    let sc: [u8; 8] = [1, 2, 3, 4, 35, 40, 50, 63];
    let mn: [u8; 8] = [0, 1, 2, 3, 20, 30, 45, 60];
    // Pack per GGML K-quant 12-byte scale layout
    for j in 0..4 {
        raw[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        raw[4 + j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        raw[4 + j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
    }

    // Set qs: low nibble = subblock_idx (0..8), high nibble = (subblock_idx + 1)
    for chunk in 0..4 {
        let base = 16 + chunk * 32;
        for l in 0..32 {
            let low = (chunk * 2) as u8;
            let high = (chunk * 2 + 1) as u8;
            raw[base + l] = low | (high << 4);
        }
    }

    let mut out = vec![0.0_f32; QK_K];
    dequantize_q4_k(&raw, &mut out);

    for sb in 0..8 {
        let expected = d.to_f32() * sc[sb] as f32 * sb as f32 - dmin.to_f32() * mn[sb] as f32;
        for l in 0..32 {
            let val = out[sb * 32 + l];
            assert!(
                (val - expected).abs() < 1e-4,
                "Q4_K sb={sb} l={l}: got {val}, expected {expected}"
            );
        }
    }
}

#[test]
fn test_q6_k_superblock_dequantize() {
    let mut raw = [0u8; Q6_K_BLOCK_BYTES];
    let d = f16::from_f32(0.5);
    raw[208..210].copy_from_slice(&d.to_le_bytes());

    // Scales: 1..=16
    for i in 0..16 {
        raw[192 + i] = (i as i8 + 1) as u8;
    }

    // Encode q1=33 (+1), q2=34 (+2), q3=31 (-1), q4=30 (-2) across both 128-halves
    for half_idx in 0..2 {
        let ql_off = half_idx * 64;
        let qh_off = half_idx * 32;
        for l in 0..32 {
            let q1: u8 = 33; // 0x21 -> low=1, hi=2
            let q2: u8 = 34; // 0x22 -> low=2, hi=2
            let q3: u8 = 31; // 0x1F -> low=15, hi=1
            let q4: u8 = 30; // 0x1E -> low=14, hi=1
            raw[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            raw[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
            raw[128 + qh_off + l] = ((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6);
        }
    }

    let mut out = vec![0.0_f32; QK_K];
    dequantize_q6_k(&raw, &mut out);

    // Check first half (scales[0..8]): q1=+1, q2=+2, q3=-1, q4=-2
    assert!((out[0] - 0.5 * 1.0 * 1.0).abs() < 1e-5);
    assert!((out[16] - 0.5 * 2.0 * 1.0).abs() < 1e-5);
    assert!((out[32] - 0.5 * 3.0 * 2.0).abs() < 1e-5);
    assert!((out[64] + 0.5 * 5.0).abs() < 1e-5);
    assert!((out[96] - 0.5 * 7.0 * (-2.0)).abs() < 1e-5);
    // Check second half (scales[8..16])
    assert!((out[128] - 0.5 * 9.0 * 1.0).abs() < 1e-5);
    assert!((out[128 + 96 + 16] - 0.5 * 16.0 * (-2.0)).abs() < 1e-5);
}

#[test]
fn test_codebook_iq4_nl_and_iq4_xs() {
    let packed_nl = [0x80u8; 16]; // low=0 (-127), high=8 (+1)
    let mut out_nl = vec![0.0_f32; 32];
    CodebookQuantizer::dequantize_iq4_nl(&packed_nl, &[0.5], &KVALUES_IQ4NL, &mut out_nl);
    assert!((out_nl[0] - (-63.5)).abs() < 1e-5);
    assert!((out_nl[16] - 0.5).abs() < 1e-5);

    // IQ4_XS 256-elem superblock
    let mut raw = [0u8; IQ4_XS_BLOCK_BYTES];
    let d = f16::from_f32(0.25);
    raw[0..2].copy_from_slice(&d.to_le_bytes());

    // Sub-block scales ls[ib] = 32 + (ib + 1) => dl = 0.25 * (ib + 1)
    let mut scales_h: u16 = 0;
    for ib in 0..8 {
        let ls = (32 + ib + 1) as u8; // 33..=40
        raw[4 + ib / 2] |= (ls & 0x0F) << (4 * (ib % 2));
        scales_h |= (((ls >> 4) & 0x03) as u16) << (2 * ib);
    }
    raw[2..4].copy_from_slice(&scales_h.to_le_bytes());

    for ib in 0..8 {
        for j in 0..16 {
            raw[8 + ib * 16 + j] = (ib as u8) | (((15 - ib) as u8) << 4);
        }
    }

    let mut out_xs = vec![0.0_f32; 256];
    CodebookQuantizer::dequantize_iq4_xs(&raw, &mut out_xs);

    for ib in 0..8 {
        let dl = d.to_f32() * (ib + 1) as f32;
        assert!((out_xs[ib * 32] - dl * KVALUES_IQ4NL[ib]).abs() < 1e-4);
        assert!((out_xs[ib * 32 + 16] - dl * KVALUES_IQ4NL[15 - ib]).abs() < 1e-4);
    }
}

#[test]
fn test_fp8_e4m3_e5m2_and_mxfp4() {
    // E4M3FN: 0x00=0.0, 0x38=1.0 (exp=7,mant=0), 0xB8=-1.0, 0x7E=448.0, 0x01=2^-9, 0x7F=NaN
    let e4m3_bytes = [0x00u8, 0x38, 0xB8, 0x7E, 0x01, 0x7F];
    let mut out = vec![0.0_f32; e4m3_bytes.len()];
    FpMicroscaleQuantizer::dequantize_fp8_e4m3(&e4m3_bytes, 2.0, &mut out);
    assert_eq!(out[0], 0.0);
    assert!((out[1] - 2.0).abs() < 1e-6);
    assert!((out[2] - (-2.0)).abs() < 1e-6);
    assert!((out[3] - 896.0).abs() < 1e-3);
    assert!((out[4] - (2.0 * 2.0_f32.powi(-9))).abs() < 1e-8);
    assert!(out[5].is_nan());

    // E5M2: 0x3C=1.0 (exp=15,mant=0), 0xBC=-1.0, 0x7B=57344.0, 0x7C=+Inf, 0x7D=NaN, 0x01=2^-16
    let e5m2_bytes = [0x3Cu8, 0xBC, 0x7B, 0x7C, 0x7D, 0x01];
    let mut out52 = vec![0.0_f32; e5m2_bytes.len()];
    FpMicroscaleQuantizer::dequantize_fp8_e5m2(&e5m2_bytes, 1.0, &mut out52);
    assert!((out52[0] - 1.0).abs() < 1e-6);
    assert!((out52[1] - (-1.0)).abs() < 1e-6);
    assert!((out52[2] - 57344.0).abs() < 1e-2);
    assert!(out52[3].is_infinite() && out52[3].is_sign_positive());
    assert!(out52[4].is_nan());
    assert!((out52[5] - 2.0_f32.powi(-16)).abs() < 1e-10);

    // MXFP4: 1 block of 32 values, UE8M0 scale = 128 -> 2^(128-127) = 2.0
    // low=0x07 (+6.0), high=0x0D (-3.0)
    let mxfp4_packed = [0xD7u8; 16];
    let mut out_mx = vec![0.0_f32; 32];
    FpMicroscaleQuantizer::dequantize_mxfp4(&mxfp4_packed, &[128], &mut out_mx);
    assert!((out_mx[0] - 12.0).abs() < 1e-6);
    assert!((out_mx[16] - (-6.0)).abs() < 1e-6);
}

#[test]
fn test_outlier_int8_and_awq_4bit() {
    let bulk = [10i8, -20, 30, 40];
    let mut out = vec![0.0_f32; 4];
    OutlierSplitQuantizer::dequantize_int8_outlier(&bulk, &[0.5, 0.25], &[2], &[123.5], &mut out);
    assert!((out[0] - 5.0).abs() < 1e-6);
    assert!((out[1] - (-5.0)).abs() < 1e-6);
    assert!((out[2] - 123.5).abs() < 1e-6);
    assert!((out[3] - 10.0).abs() < 1e-6);

    // AWQ 4-bit: 2 rows x 8 cols, group_size = 2
    // row 0: q = [0..8], row 1: q = [8..16], zero = [2; 8], scale = [0.5; 8]
    let mut w0 = 0u32;
    let mut w1 = 0u32;
    let mut z0 = 0u32;
    for k in 0..8u32 {
        w0 |= k << (k * 4);
        w1 |= (k + 8) << (k * 4);
        z0 |= 2 << (k * 4);
    }
    let scales = [0.5_f32; 8];
    let mut awq_out = vec![0.0_f32; 16];
    OutlierSplitQuantizer::dequantize_awq_4bit(&[w0, w1], &[z0], &scales, 8, 2, &mut awq_out);
    for k in 0..8 {
        assert!((awq_out[k] - ((k as f32 - 2.0) * 0.5)).abs() < 1e-6);
        assert!((awq_out[8 + k] - (((k + 8) as f32 - 2.0) * 0.5)).abs() < 1e-6);
    }
}

#[test]
fn test_subbit_bitnet_ternary_and_nf4() {
    // BitNet b1.58: trits [-1, 0, +1, +1, -1] => digits [0, 1, 2, 2, 0]
    let packed_trit = 3 + 2 * 9 + 2 * 27;
    let mut out_b158 = vec![0.0_f32; 5];
    SubBitQuantizer::dequantize_bitnet_b158(&[packed_trit], 2.0, &mut out_b158);
    assert_eq!(out_b158, vec![-2.0, 0.0, 2.0, 2.0, -2.0]);

    // Ternary 2-bit: codes [0, 1, 2, 0] => 0 + (1<<2) + (2<<4) = 36
    let mut out_t2 = vec![0.0_f32; 4];
    SubBitQuantizer::dequantize_ternary_2bit(&[36], 3.0, &mut out_t2);
    assert_eq!(out_t2, vec![0.0, 3.0, -3.0, 0.0]);

    // NF4: byte 0 = (7 | (15 << 4)) => LUT[7]=0.0, LUT[15]=1.0; byte 1 = (0 | (8 << 4)) => -1.0, LUT[8]
    let mut out_nf4 = vec![0.0_f32; 4];
    SubBitQuantizer::dequantize_nf4(&[0xF7, 0x80], &[2.0, 0.5], 2, &mut out_nf4);
    assert!((out_nf4[0] - 0.0).abs() < 1e-6);
    assert!((out_nf4[1] - 2.0).abs() < 1e-6);
    assert!((out_nf4[2] - (-0.5)).abs() < 1e-6);
    assert!((out_nf4[3] - NF4_LUT[8] * 0.5).abs() < 1e-6);
}

#[test]
fn test_sparse_block_and_2of4() {
    let mut out_bs = vec![0.0_f32; 8];
    SparseQuantizer::dequantize_block_sparse(&[1.0, 2.0, 3.0, 4.0], &[1], 4, &mut out_bs);
    assert_eq!(out_bs, vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);

    // 2:4 sparse: group 0 positions (0, 3) => nibble (0 | (3<<2)) = 0x0C;
    // group 1 positions (1, 2) => nibble (1 | (2<<2)) = 0x09 => byte = 0x9C
    let mut out_24 = vec![0.0_f32; 8];
    SparseQuantizer::dequantize_2of4_sparse(&[1.5, -2.5, 3.5, 4.5], &[0x9C], &mut out_24);
    assert_eq!(out_24, vec![1.5, 0.0, 0.0, -2.5, 0.0, 3.5, 4.5, 0.0]);
}

#[test]
fn test_updated_format_map_families() {
    for name in [
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q5_0", "Q5_1", "Q5_K_M", "Q8_K", "UD-Q4_XL", "UD-Q8_XL",
    ] {
        assert_eq!(map_format(name), FamilyId::F1, "{name}");
    }
    for name in ["IQ1_S", "IQ2_XXS", "IQ3_XXS", "UD-IQ1_S", "UD-IQ3_XXS"] {
        assert_eq!(map_format(name), FamilyId::F2, "{name}");
    }
    for name in [
        "FP8-E4M3FN",
        "FP8-E5M2",
        "NVFP4",
        "OCP-MXFP4",
        "MXFP6",
        "MXFP8",
        "OCP-MXFP8",
    ] {
        assert_eq!(map_format(name), FamilyId::F3, "{name}");
    }
    for name in ["Q1_0", "Q1_0_g128", "PTQ1_0", "PQ2_0"] {
        assert_eq!(map_format(name), FamilyId::F5, "{name}");
    }
}

#[test]
fn test_subbit_q1_0_g128_ptq1_0_pq2_0() {
    let q1_in: Vec<f32> = (0..Q1_0_BLOCK_SIZE)
        .map(|i| if i % 2 == 0 { 1.25 } else { -1.25 })
        .collect();
    let q1_raw = quantize_q1_0_g128(&q1_in);
    assert_eq!(q1_raw.len(), Q1_0_G128_BLOCK_BYTES);
    let mut q1_out = vec![0.0_f32; Q1_0_BLOCK_SIZE];
    dequantize_q1_0_g128(&q1_raw, &mut q1_out);
    assert_eq!(q1_out, q1_in);
    assert_eq!(
        dequantize_gguf_tensor(DType::Q1_0_g128, &q1_raw, Q1_0_BLOCK_SIZE).unwrap(),
        q1_in
    );
    assert_eq!(
        dequantize_gguf_tensor(DType::Q1_0, &q1_raw, Q1_0_BLOCK_SIZE).unwrap(),
        q1_in
    );

    let ptq_in: Vec<f32> = (0..PTQ1_0_BLOCK_SIZE)
        .map(|i| match i % 3 {
            0 => 2.5,
            1 => 0.0,
            _ => -2.5,
        })
        .collect();
    let ptq_raw = quantize_ptq1_0(&ptq_in);
    assert_eq!(ptq_raw.len(), PTQ1_0_BLOCK_BYTES);
    let mut ptq_out = vec![0.0_f32; PTQ1_0_BLOCK_SIZE];
    dequantize_ptq1_0(&ptq_raw, &mut ptq_out);
    assert_eq!(ptq_out, ptq_in);
    assert_eq!(
        dequantize_gguf_tensor(DType::PTQ1_0, &ptq_raw, PTQ1_0_BLOCK_SIZE).unwrap(),
        ptq_in
    );

    let mut pq2_raw = [0u8; PQ2_0_BLOCK_BYTES];
    pq2_raw[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
    // slots 0..4 = [0, 1, 2, 3] => [0.0, +2.0, -2.0, 1.0]
    pq2_raw[2..34].fill(0xE4);
    let mut pq2_out = vec![0.0_f32; PQ2_0_BLOCK_SIZE];
    dequantize_pq2_0(&pq2_raw, &mut pq2_out);
    assert_eq!(&pq2_out[..4], &[0.0, 2.0, -2.0, 1.0]);
    assert_eq!(
        dequantize_gguf_tensor(DType::PQ2_0, &pq2_raw, PQ2_0_BLOCK_SIZE).unwrap(),
        pq2_out
    );
}

#[test]
fn test_microscale_nvfp4_mxfp8_mxfp6() {
    // NVFP4: 16 elems, E4M3FN local scale 0x40 (2.0) * global_scale 0.5 = 1.0
    let nv_packed = [0xD7u8; 8];
    let mut nv_out = [0.0_f32; NVFP4_BLOCK_SIZE];
    FpMicroscaleQuantizer::dequantize_nvfp4(&nv_packed, &[0x40], 0.5, &mut nv_out);
    for i in 0..8 {
        assert!((nv_out[2 * i] - 6.0).abs() < 1e-6);
        assert!((nv_out[2 * i + 1] - (-3.0)).abs() < 1e-6);
    }

    // MXFP8 E4M3 & E5M2 + GGUF interleaved MXFP8
    let mut mxfp8_out = [0.0_f32; MXFP8_BLOCK_SIZE];
    FpMicroscaleQuantizer::dequantize_mxfp8_e4m3(&[0x38u8; 32], &[128], &mut mxfp8_out);
    assert!(mxfp8_out.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    FpMicroscaleQuantizer::dequantize_mxfp8_e5m2(&[0xBCu8; 32], &[126], &mut mxfp8_out);
    assert!(mxfp8_out.iter().all(|&v| (v + 0.5).abs() < 1e-6));

    let mut gguf_mxfp8 = [0xB8u8; 33]; // E4M3 -1.0 * UE8M0(129)=4.0 => -4.0
    gguf_mxfp8[0] = 129;
    let mxfp8_gguf = dequantize_gguf_tensor(DType::MXFP8, &gguf_mxfp8, 32).unwrap();
    assert!(mxfp8_gguf.iter().all(|&v| (v + 4.0).abs() < 1e-6));

    // MXFP6 E3M2: [1.0 (0x0C), -3.0 (0x32), 0.0625 (0x01), 28.0 (0x1F)] * scale 2.0 (UE8M0=128)
    let w = 0x0Cu32 | (0x32u32 << 6) | (0x01u32 << 12) | (0x1Fu32 << 18);
    let wb = w.to_le_bytes();
    let mut mxfp6_packed = [0u8; 24];
    for c in 0..8 {
        mxfp6_packed[c * 3..c * 3 + 3].copy_from_slice(&wb[..3]);
    }
    let mut mxfp6_out = [0.0_f32; MXFP6_BLOCK_SIZE];
    FpMicroscaleQuantizer::dequantize_mxfp6_e3m2(&mxfp6_packed, &[128], &mut mxfp6_out);
    assert!((mxfp6_out[0] - 2.0).abs() < 1e-6);
    assert!((mxfp6_out[1] + 6.0).abs() < 1e-6);
    assert!((mxfp6_out[2] - 0.125).abs() < 1e-6);
    assert!((mxfp6_out[3] - 56.0).abs() < 1e-6);

    let mut gguf_mxfp6 = [0u8; 25];
    gguf_mxfp6[0] = 128;
    gguf_mxfp6[1..25].copy_from_slice(&mxfp6_packed);
    assert_eq!(
        dequantize_gguf_tensor(DType::MXFP6, &gguf_mxfp6, 32).unwrap(),
        mxfp6_out.to_vec()
    );
}

#[test]
fn test_affine_q5_0_q5_1_q2_k_q3_k_q5_k_q8_k() {
    // Q5_0: d=0.5, qh: bit 0 = 1 (x0=+1-16? no: 1|16=17 => 17-16=+1), bit 16 = 0 (2 => 2-16=-14)
    let mut q5_0 = [0u8; Q5_0_BLOCK_BYTES];
    q5_0[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5_0[2..6].copy_from_slice(&0x0000_0001u32.to_le_bytes());
    q5_0[6..22].fill(0x21); // low=1, high=2
    let mut out32 = [0.0_f32; 32];
    dequantize_q5_0(&q5_0, &mut out32);
    assert!((out32[0] - 0.5).abs() < 1e-5); // (17 - 16) * 0.5
    assert!((out32[1] - (-7.5)).abs() < 1e-5); // (1 - 16) * 0.5
    assert!((out32[16] - (-7.0)).abs() < 1e-5); // (2 - 16) * 0.5
    assert_eq!(
        dequantize_gguf_tensor(DType::Q5_0, &q5_0, 32).unwrap(),
        out32
    );

    // Q5_1: d=0.5, m=-1.0, qh=0x0001_0001 => elem 0 = 17*0.5-1 = 7.5, elem 16 = 18*0.5-1 = 8.0
    let mut q5_1 = [0u8; Q5_1_BLOCK_BYTES];
    q5_1[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5_1[2..4].copy_from_slice(&f16::from_f32(-1.0).to_le_bytes());
    q5_1[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    q5_1[8..24].fill(0x21);
    dequantize_q5_1(&q5_1, &mut out32);
    assert!((out32[0] - 7.5).abs() < 1e-5);
    assert!((out32[16] - 8.0).abs() < 1e-5);
    assert_eq!(
        dequantize_gguf_tensor(DType::Q5_1, &q5_1, 32).unwrap(),
        out32
    );

    // Q2_K: scale=2, min_scale=1 (0x12), d=0.5, dmin=0.25, qs=0x03 (q=3 at shift 0)
    let mut q2k = [0u8; Q2_K_BLOCK_BYTES];
    q2k[0] = 0x12;
    q2k[16..80].fill(0x03);
    q2k[80..82].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q2k[82..84].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    let mut out256 = [0.0_f32; QK_K];
    dequantize_q2_k(&q2k, &mut out256);
    // elem 0: (0.5*2)*3 - (0.25*1) = 2.75
    assert!((out256[0] - 2.75).abs() < 1e-5);
    assert_eq!(
        dequantize_gguf_tensor(DType::Q2_K, &q2k, QK_K).unwrap(),
        out256
    );

    // Q3_K: scales[0] = 34 (low=2, hi=2 => aux0[0]=2, tmp[0]=2) -> dl = d * (34-32) = 2*d
    let mut q3k = [0u8; Q3_K_BLOCK_BYTES];
    q3k[0] = 0x01; // hm[0] bit 0 = 1 => q0 = (qs&3) - 0
    q3k[32] = 0x02; // q0 = 2; elem 1 has hm[1]=0 => q1 = (0 - 4) = -4
    q3k[96] = 0x02;
    q3k[104] = 0x02;
    q3k[108..110].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    dequantize_q3_k(&q3k, &mut out256);
    assert!((out256[0] - 2.0).abs() < 1e-5);
    assert!((out256[1] + 4.0).abs() < 1e-5);
    assert_eq!(
        dequantize_gguf_tensor(DType::Q3_K_M, &q3k, QK_K).unwrap(),
        out256
    );

    // Q5_K: d=0.5, dmin=0.25, sc[0]=2, mn[0]=1, qh[0]=0x01 (h1=16, h2=0), qs[0]=0x31 (q0=1, q1=3)
    let mut q5k = [0u8; Q5_K_BLOCK_BYTES];
    q5k[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5k[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    q5k[4] = 2;
    q5k[8] = 1;
    q5k[16] = 0x01;
    q5k[48] = 0x31;
    dequantize_q5_k(&q5k, &mut out256);
    // elem 0: (0.5*2)*(1+16) - 0.25*1 = 16.75; elem 32: 0 - 0 = 0.0
    assert!((out256[0] - 16.75).abs() < 1e-4);
    assert_eq!(
        dequantize_gguf_tensor(DType::Q5_K_M, &q5k, QK_K).unwrap(),
        out256
    );

    // Q8_K: d=0.25 (f32), qs[i] = i as i8
    let mut q8k = [0u8; Q8_K_BLOCK_BYTES];
    q8k[0..4].copy_from_slice(&0.25_f32.to_le_bytes());
    for i in 0..QK_K {
        q8k[4 + i] = (i as i8) as u8;
    }
    dequantize_q8_k(&q8k, &mut out256);
    assert!((out256[0] - 0.0).abs() < 1e-6);
    assert!((out256[12] - 3.0).abs() < 1e-6);
    assert!((out256[255] + 0.25).abs() < 1e-6);
    assert_eq!(
        dequantize_gguf_tensor(DType::Q8_K, &q8k, QK_K).unwrap(),
        out256
    );
}

#[test]
fn test_codebook_iq1_s_iq2_xxs_iq3_xxs_and_gguf_dispatch() {
    // IQ1_S: grid[0] = all -1i8; d = 1.0, qh[0] = 0x8000 => dl = 1.0, delta = -0.125 => -1.125
    let mut iq1 = [0u8; IQ1_S_BLOCK_BYTES];
    iq1[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    iq1[34..36].copy_from_slice(&0x8000u16.to_le_bytes());
    let mut out = vec![0.0_f32; IQ1_S_BLOCK_SIZE];
    CodebookQuantizer::dequantize_iq1_s(&iq1, &mut out);
    assert!((out[0] - (-1.125)).abs() < 1e-5);
    assert!((out[32] - (-0.875)).abs() < 1e-5);
    assert_eq!(
        dequantize_gguf_tensor(DType::IQ1_S, &iq1, IQ1_S_BLOCK_SIZE).unwrap(),
        out
    );

    // IQ2_XXS: d=1.0, grid[1]=0x080808080808082b (elem 0 = 43), aux1 = (1<<28) | 1 => db=0.375, sign0=-1
    let mut iq2 = [0u8; IQ2_XXS_BLOCK_BYTES];
    iq2[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    iq2[2..6].copy_from_slice(&1u32.to_le_bytes());
    iq2[6..10].copy_from_slice(&((1u32 << 28) | 1u32).to_le_bytes());
    let mut out2 = vec![0.0_f32; IQ2_XXS_BLOCK_SIZE];
    CodebookQuantizer::dequantize_iq2_xxs(&iq2, &mut out2);
    assert!((out2[0] - (-0.375 * 43.0)).abs() < 1e-4);
    assert!((out2[1] - (0.375 * 8.0)).abs() < 1e-4);
    assert_eq!(
        dequantize_gguf_tensor(DType::IQ2_XXS, &iq2, IQ2_XXS_BLOCK_SIZE).unwrap(),
        out2
    );

    // IQ3_XXS: d=2.0, qs[0]=1 (grid1=0x04040414 => byte0=20), aux=1 => db=0.25, sign0=-1
    let mut iq3 = [0u8; IQ3_XXS_BLOCK_BYTES];
    iq3[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
    iq3[2] = 1;
    iq3[66..70].copy_from_slice(&1u32.to_le_bytes());
    let mut out3 = vec![0.0_f32; IQ3_XXS_BLOCK_SIZE];
    CodebookQuantizer::dequantize_iq3_xxs(&iq3, &mut out3);
    assert!((out3[0] - (-5.0)).abs() < 1e-5);
    assert!((out3[1] - 1.0).abs() < 1e-5);
    assert_eq!(
        dequantize_gguf_tensor(DType::IQ3_XXS, &iq3, IQ3_XXS_BLOCK_SIZE).unwrap(),
        out3
    );

    // Bounds & error validation in dequantize_gguf_tensor
    assert!(dequantize_gguf_tensor(DType::IQ3_XXS, &iq3[..97], IQ3_XXS_BLOCK_SIZE).is_err());
    assert!(dequantize_gguf_tensor(DType::IQ1_S, &iq1, 255).is_err());
    assert!(dequantize_gguf_tensor(DType::NF4, &[0u8; 16], 32).is_err());
}
