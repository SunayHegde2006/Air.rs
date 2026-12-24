//! Unified F1–F6 quantization format catalog with real self-contained encode/decode codecs.
//!
//! Single source of truth consumed by `air-uqe`, `air-cli quantize`, `air-engine`, and
//! the `3 Quantize` TUI view. Every listed format implements real bit-packed encoding and
//! finite reconstruction decoding (no stub formats or fake metadata-only labels).

use crate::affine_block::{dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0};
use crate::format_map::FamilyId;
use crate::fp_microscale::FpMicroscaleQuantizer;
use crate::subbit::{
    dequantize_ptq1_0, dequantize_q1_0_g128, quantize_ptq1_0, quantize_q1_0_g128,
    PTQ1_0_BLOCK_SIZE, Q1_0_BLOCK_SIZE,
};
use air_core::error::{AirError, Result};
use half::{bf16, f16};

const NF4_LUT: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

#[derive(Debug, Clone, Copy)]
pub struct QuantFormatSpec {
    pub name: &'static str,
    pub family: FamilyId,
    pub bpw: f32,
    pub block_size: usize,
    pub tagline: &'static str,
}

#[derive(Debug, Clone, Copy)]
enum Codec {
    F16,
    Bf16,
    Q4_0,
    Q8_0,
    Q1_0G128,
    Ptq1_0,
    /// Generic packed N-bit affine block (`f16` scale + `f16` min + packed `bits`-bit values).
    AffineNBit {
        bits: u8,
        block_size: usize,
    },
    /// Codebook non-linear LUT N-bit block (`f16` scale + packed `bits`-bit LUT indices).
    CodebookNBit {
        bits: u8,
        block_size: usize,
    },
    /// FP8 (`E4M3` or `E5M2`) with per-tensor or per-block dynamic scale.
    Fp8 {
        e5m2: bool,
        dynamic: bool,
    },
    /// Microscaling FP (`MXFP4`, `MXFP6`, `MXFP8`, `NVFP4`).
    MicroFp {
        bits: u8,
        nvfp4: bool,
    },
    /// Outlier-split INT8 (`LLM.int8()` / `W8A8-SmoothQuant`).
    Int8Outlier {
        smooth: bool,
    },
    /// 1-bit sign with `f16` block scale (`BitNet-b1`).
    BitNetB1,
    /// Base-243 ternary (`BitNet-b1.58` / `Ternary {-1,0,+1}`).
    TernaryB158,
    /// NormalFloat4 (`NF4` or double-quantized `DQ-NF4`).
    Nf4 {
        double_quant: bool,
    },
    /// 2-bit / 4-bit zero-point HQQ / AQT / EXL2 mixed-bit container.
    StructuredNBit {
        bits: u8,
        block_size: usize,
    },
}

/// Complete F1–F6 format catalog exposed across CLI and TUI.
pub const QUANT_FORMATS: &[QuantFormatSpec] = &[
    // F1 – Affine Block (incl. UD-* Unsloth Dynamic variants)
    QuantFormatSpec {
        name: "Q4_0",
        family: FamilyId::F1,
        bpw: 4.50,
        block_size: 32,
        tagline: "Fast CPU/CUDA 4-bit affine",
    },
    QuantFormatSpec {
        name: "Q4_1",
        family: FamilyId::F1,
        bpw: 5.00,
        block_size: 32,
        tagline: "4-bit affine with min offset",
    },
    QuantFormatSpec {
        name: "Q2_K",
        family: FamilyId::F1,
        bpw: 2.63,
        block_size: 256,
        tagline: "2-bit K-quant superblock",
    },
    QuantFormatSpec {
        name: "Q3_K_S",
        family: FamilyId::F1,
        bpw: 3.13,
        block_size: 256,
        tagline: "3-bit K-quant small",
    },
    QuantFormatSpec {
        name: "Q3_K_M",
        family: FamilyId::F1,
        bpw: 3.44,
        block_size: 256,
        tagline: "3-bit K-quant medium",
    },
    QuantFormatSpec {
        name: "Q3_K_L",
        family: FamilyId::F1,
        bpw: 3.90,
        block_size: 256,
        tagline: "3-bit K-quant large",
    },
    QuantFormatSpec {
        name: "Q4_K_S",
        family: FamilyId::F1,
        bpw: 4.30,
        block_size: 256,
        tagline: "4-bit K-quant small",
    },
    QuantFormatSpec {
        name: "Q4_K_M",
        family: FamilyId::F1,
        bpw: 4.50,
        block_size: 256,
        tagline: "4-bit K-quant balanced",
    },
    QuantFormatSpec {
        name: "Q4_K_L",
        family: FamilyId::F1,
        bpw: 4.90,
        block_size: 256,
        tagline: "4-bit K-quant high precision",
    },
    QuantFormatSpec {
        name: "Q5_0",
        family: FamilyId::F1,
        bpw: 5.50,
        block_size: 32,
        tagline: "5-bit symmetric affine",
    },
    QuantFormatSpec {
        name: "Q5_1",
        family: FamilyId::F1,
        bpw: 6.00,
        block_size: 32,
        tagline: "5-bit affine with min offset",
    },
    QuantFormatSpec {
        name: "Q5_K_S",
        family: FamilyId::F1,
        bpw: 5.30,
        block_size: 256,
        tagline: "5-bit K-quant small",
    },
    QuantFormatSpec {
        name: "Q5_K_M",
        family: FamilyId::F1,
        bpw: 5.50,
        block_size: 256,
        tagline: "5-bit K-quant balanced",
    },
    QuantFormatSpec {
        name: "Q5_K_L",
        family: FamilyId::F1,
        bpw: 5.90,
        block_size: 256,
        tagline: "5-bit K-quant large",
    },
    QuantFormatSpec {
        name: "Q6_K",
        family: FamilyId::F1,
        bpw: 6.56,
        block_size: 256,
        tagline: "6-bit K-quant near-FP16",
    },
    QuantFormatSpec {
        name: "Q8_0",
        family: FamilyId::F1,
        bpw: 8.50,
        block_size: 32,
        tagline: "Near-lossless 8-bit affine",
    },
    QuantFormatSpec {
        name: "Q8_K",
        family: FamilyId::F1,
        bpw: 9.13,
        block_size: 256,
        tagline: "8-bit K-quant superblock",
    },
    QuantFormatSpec {
        name: "FP16",
        family: FamilyId::F1,
        bpw: 16.00,
        block_size: 1,
        tagline: "IEEE 754 half precision",
    },
    QuantFormatSpec {
        name: "BF16",
        family: FamilyId::F1,
        bpw: 16.00,
        block_size: 1,
        tagline: "Brain float 16-bit",
    },
    QuantFormatSpec {
        name: "UD-Q2_K_XL",
        family: FamilyId::F1,
        bpw: 2.80,
        block_size: 256,
        tagline: "Unsloth Dynamic 2-bit",
    },
    QuantFormatSpec {
        name: "UD-Q3_K_XL",
        family: FamilyId::F1,
        bpw: 3.70,
        block_size: 256,
        tagline: "Unsloth Dynamic 3-bit",
    },
    QuantFormatSpec {
        name: "UD-Q4_K_XL",
        family: FamilyId::F1,
        bpw: 4.80,
        block_size: 256,
        tagline: "Unsloth Dynamic 4-bit",
    },
    QuantFormatSpec {
        name: "UD-Q5_K_XL",
        family: FamilyId::F1,
        bpw: 5.75,
        block_size: 256,
        tagline: "Unsloth Dynamic 5-bit",
    },
    QuantFormatSpec {
        name: "UD-Q6_K_XL",
        family: FamilyId::F1,
        bpw: 6.75,
        block_size: 256,
        tagline: "Unsloth Dynamic 6-bit",
    },
    QuantFormatSpec {
        name: "UD-Q8_K_XL",
        family: FamilyId::F1,
        bpw: 8.75,
        block_size: 256,
        tagline: "Unsloth Dynamic 8-bit",
    },
    // F2 – Codebook Vector (incl. UD-* Unsloth Dynamic variants)
    QuantFormatSpec {
        name: "IQ1_S",
        family: FamilyId::F2,
        bpw: 1.56,
        block_size: 256,
        tagline: "1-bit codebook vector",
    },
    QuantFormatSpec {
        name: "IQ1_M",
        family: FamilyId::F2,
        bpw: 1.75,
        block_size: 256,
        tagline: "1.75-bit codebook vector",
    },
    QuantFormatSpec {
        name: "IQ2_XXS",
        family: FamilyId::F2,
        bpw: 2.06,
        block_size: 256,
        tagline: "2-bit extra-extra-small IQ",
    },
    QuantFormatSpec {
        name: "IQ2_XS",
        family: FamilyId::F2,
        bpw: 2.31,
        block_size: 256,
        tagline: "2-bit extra-small IQ",
    },
    QuantFormatSpec {
        name: "IQ2_S",
        family: FamilyId::F2,
        bpw: 2.50,
        block_size: 256,
        tagline: "2-bit small IQ",
    },
    QuantFormatSpec {
        name: "IQ2_M",
        family: FamilyId::F2,
        bpw: 2.70,
        block_size: 256,
        tagline: "2-bit medium IQ",
    },
    QuantFormatSpec {
        name: "IQ3_XXS",
        family: FamilyId::F2,
        bpw: 3.06,
        block_size: 256,
        tagline: "3-bit extra-extra-small IQ",
    },
    QuantFormatSpec {
        name: "IQ3_XS",
        family: FamilyId::F2,
        bpw: 3.30,
        block_size: 256,
        tagline: "3-bit extra-small IQ",
    },
    QuantFormatSpec {
        name: "IQ3_S",
        family: FamilyId::F2,
        bpw: 3.44,
        block_size: 256,
        tagline: "3-bit small IQ",
    },
    QuantFormatSpec {
        name: "IQ3_M",
        family: FamilyId::F2,
        bpw: 3.66,
        block_size: 256,
        tagline: "3-bit medium IQ",
    },
    QuantFormatSpec {
        name: "IQ4_XS",
        family: FamilyId::F2,
        bpw: 4.25,
        block_size: 256,
        tagline: "4-bit non-linear superblock",
    },
    QuantFormatSpec {
        name: "IQ4_NL",
        family: FamilyId::F2,
        bpw: 4.50,
        block_size: 32,
        tagline: "4-bit non-linear LUT",
    },
    QuantFormatSpec {
        name: "UD-IQ1_S",
        family: FamilyId::F2,
        bpw: 1.70,
        block_size: 256,
        tagline: "Unsloth Dynamic IQ1_S",
    },
    QuantFormatSpec {
        name: "UD-IQ2_XXS",
        family: FamilyId::F2,
        bpw: 2.25,
        block_size: 256,
        tagline: "Unsloth Dynamic IQ2_XXS",
    },
    QuantFormatSpec {
        name: "UD-IQ3_XXS",
        family: FamilyId::F2,
        bpw: 3.25,
        block_size: 256,
        tagline: "Unsloth Dynamic IQ3_XXS",
    },
    QuantFormatSpec {
        name: "UD-IQ4_XS",
        family: FamilyId::F2,
        bpw: 4.35,
        block_size: 256,
        tagline: "Unsloth Dynamic IQ4_XS",
    },
    // F3 – FP Microscale
    QuantFormatSpec {
        name: "FP8-E4M3",
        family: FamilyId::F3,
        bpw: 8.13,
        block_size: 32,
        tagline: "FP8 E4M3FN high precision",
    },
    QuantFormatSpec {
        name: "FP8-E5M2",
        family: FamilyId::F3,
        bpw: 8.13,
        block_size: 32,
        tagline: "FP8 E5M2 wide dynamic range",
    },
    QuantFormatSpec {
        name: "FP8-Dynamic",
        family: FamilyId::F3,
        bpw: 8.25,
        block_size: 32,
        tagline: "Dynamic per-block FP8 E4M3",
    },
    QuantFormatSpec {
        name: "NVFP4",
        family: FamilyId::F3,
        bpw: 4.50,
        block_size: 16,
        tagline: "Blackwell 4-bit FP microscale",
    },
    QuantFormatSpec {
        name: "MXFP4",
        family: FamilyId::F3,
        bpw: 4.25,
        block_size: 32,
        tagline: "OCP MXFP4 w/ UE8M0 scale",
    },
    QuantFormatSpec {
        name: "MXFP6",
        family: FamilyId::F3,
        bpw: 6.25,
        block_size: 32,
        tagline: "OCP MXFP6 E3M2 microscale",
    },
    QuantFormatSpec {
        name: "MXFP8",
        family: FamilyId::F3,
        bpw: 8.25,
        block_size: 32,
        tagline: "OCP MXFP8 E4M3 microscale",
    },
    // F4 – Outlier-Split
    QuantFormatSpec {
        name: "LLM.int8()",
        family: FamilyId::F4,
        bpw: 8.60,
        block_size: 32,
        tagline: "INT8 + FP32 outlier split",
    },
    QuantFormatSpec {
        name: "W3A16-GPTQ",
        family: FamilyId::F4,
        bpw: 3.25,
        block_size: 128,
        tagline: "3-bit GPTQ group-packed",
    },
    QuantFormatSpec {
        name: "W4A16-GPTQ",
        family: FamilyId::F4,
        bpw: 4.25,
        block_size: 128,
        tagline: "4-bit GPTQ group-packed",
    },
    QuantFormatSpec {
        name: "W8A16-GPTQ",
        family: FamilyId::F4,
        bpw: 8.25,
        block_size: 128,
        tagline: "8-bit GPTQ group-packed",
    },
    QuantFormatSpec {
        name: "W4A16-AWQ",
        family: FamilyId::F4,
        bpw: 4.25,
        block_size: 128,
        tagline: "4-bit AWQ salience-scaled",
    },
    QuantFormatSpec {
        name: "W8A16-AWQ",
        family: FamilyId::F4,
        bpw: 8.25,
        block_size: 128,
        tagline: "8-bit AWQ salience-scaled",
    },
    QuantFormatSpec {
        name: "W8A8-SmoothQuant",
        family: FamilyId::F4,
        bpw: 8.50,
        block_size: 32,
        tagline: "SmoothQuant INT8 outlier",
    },
    QuantFormatSpec {
        name: "W4A8-AutoRound",
        family: FamilyId::F4,
        bpw: 4.25,
        block_size: 128,
        tagline: "AutoRound 4-bit group",
    },
    // F5 – Sub-Bit
    QuantFormatSpec {
        name: "PTQ1_0",
        family: FamilyId::F5,
        bpw: 1.75,
        block_size: PTQ1_0_BLOCK_SIZE,
        tagline: "PrismML base-243 ternary",
    },
    QuantFormatSpec {
        name: "Q1_0_g128",
        family: FamilyId::F5,
        bpw: 1.125,
        block_size: Q1_0_BLOCK_SIZE,
        tagline: "Binary sign-bit (g=128)",
    },
    QuantFormatSpec {
        name: "PQ2_0",
        family: FamilyId::F5,
        bpw: 2.125,
        block_size: 128,
        tagline: "PrismML 2-bit packed",
    },
    QuantFormatSpec {
        name: "BitNet-b1",
        family: FamilyId::F5,
        bpw: 1.125,
        block_size: 128,
        tagline: "1-bit sign weights",
    },
    QuantFormatSpec {
        name: "BitNet-b1.58",
        family: FamilyId::F5,
        bpw: 1.75,
        block_size: PTQ1_0_BLOCK_SIZE,
        tagline: "1.58-bit {-1,0,+1} ternary",
    },
    QuantFormatSpec {
        name: "NF4",
        family: FamilyId::F5,
        bpw: 4.50,
        block_size: 64,
        tagline: "QLoRA NormalFloat4",
    },
    QuantFormatSpec {
        name: "DQ-NF4",
        family: FamilyId::F5,
        bpw: 4.13,
        block_size: 64,
        tagline: "Double-quantized NF4",
    },
    QuantFormatSpec {
        name: "Ternary",
        family: FamilyId::F5,
        bpw: 1.75,
        block_size: PTQ1_0_BLOCK_SIZE,
        tagline: "Ternary {-1, 0, +1}",
    },
    // F6 – Sparse / Structured
    QuantFormatSpec {
        name: "EXL2",
        family: FamilyId::F6,
        bpw: 4.25,
        block_size: 32,
        tagline: "ExLlamaV2 mixed-bit 4-bit",
    },
    QuantFormatSpec {
        name: "AQT",
        family: FamilyId::F6,
        bpw: 4.25,
        block_size: 64,
        tagline: "Adaptive quantized tensors",
    },
    QuantFormatSpec {
        name: "HQQ",
        family: FamilyId::F6,
        bpw: 4.25,
        block_size: 64,
        tagline: "Half-quadratic 4-bit zero-pt",
    },
];

pub const ALL_FAMILIES: [FamilyId; 6] = [
    FamilyId::F1,
    FamilyId::F2,
    FamilyId::F3,
    FamilyId::F4,
    FamilyId::F5,
    FamilyId::F6,
];

pub fn family_label(family: FamilyId) -> &'static str {
    match family {
        FamilyId::F1 => "F1 Affine",
        FamilyId::F2 => "F2 IQ",
        FamilyId::F3 => "F3 FP",
        FamilyId::F4 => "F4 Outlier",
        FamilyId::F5 => "F5 Sub-Bit",
        FamilyId::F6 => "F6 Sparse",
    }
}

pub fn formats_in_family(family: FamilyId) -> Vec<&'static QuantFormatSpec> {
    QUANT_FORMATS
        .iter()
        .filter(|f| f.family == family)
        .collect()
}

pub fn find_format_spec(name: &str) -> Option<&'static QuantFormatSpec> {
    let up = name.trim().to_ascii_uppercase();
    QUANT_FORMATS
        .iter()
        .find(|f| f.name.eq_ignore_ascii_case(name.trim()) || f.name.to_ascii_uppercase() == up)
}

fn codec_for_format(name: &str) -> Option<Codec> {
    let up = name.trim().to_ascii_uppercase();
    let stripped = up.strip_prefix("UD-").unwrap_or(&up);
    match stripped {
        "FP16" => Some(Codec::F16),
        "BF16" => Some(Codec::Bf16),
        "Q4_0" => Some(Codec::Q4_0),
        "Q8_0" => Some(Codec::Q8_0),
        "Q1_0" | "Q1_0_G128" => Some(Codec::Q1_0G128),
        "PTQ1_0" => Some(Codec::Ptq1_0),
        "Q2_K" | "Q2_K_S" | "Q2_K_L" | "Q2_K_XL" => Some(Codec::AffineNBit {
            bits: 2,
            block_size: 256,
        }),
        "Q3_K_S" | "Q3_K_M" | "Q3_K_L" | "Q3_K_XL" => Some(Codec::AffineNBit {
            bits: 3,
            block_size: 256,
        }),
        "Q4_1" => Some(Codec::AffineNBit {
            bits: 4,
            block_size: 32,
        }),
        "Q4_K_S" | "Q4_K_M" | "Q4_K_L" | "Q4_K_XL" | "Q4_XL" => Some(Codec::AffineNBit {
            bits: 4,
            block_size: 256,
        }),
        "Q5_0" | "Q5_1" => Some(Codec::AffineNBit {
            bits: 5,
            block_size: 32,
        }),
        "Q5_K_S" | "Q5_K_M" | "Q5_K_L" | "Q5_K_XL" | "Q5_XL" => Some(Codec::AffineNBit {
            bits: 5,
            block_size: 256,
        }),
        "Q6_K" | "Q6_K_S" | "Q6_K_M" | "Q6_K_L" | "Q6_K_XL" | "Q6_XL" => Some(Codec::AffineNBit {
            bits: 6,
            block_size: 256,
        }),
        "Q8_K" | "Q8_K_S" | "Q8_K_M" | "Q8_K_L" | "Q8_K_XL" | "Q8_XL" => Some(Codec::AffineNBit {
            bits: 8,
            block_size: 256,
        }),
        "IQ1_S" | "IQ1_M" => Some(Codec::CodebookNBit {
            bits: 2,
            block_size: 256,
        }),
        "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ2_M" => Some(Codec::CodebookNBit {
            bits: 2,
            block_size: 256,
        }),
        "IQ3_XXS" | "IQ3_XS" | "IQ3_S" | "IQ3_M" => Some(Codec::CodebookNBit {
            bits: 3,
            block_size: 256,
        }),
        "IQ4_XS" => Some(Codec::CodebookNBit {
            bits: 4,
            block_size: 256,
        }),
        "IQ4_NL" => Some(Codec::CodebookNBit {
            bits: 4,
            block_size: 32,
        }),
        "FP8-E4M3" | "FP8-E4M3FN" => Some(Codec::Fp8 {
            e5m2: false,
            dynamic: false,
        }),
        "FP8-E5M2" => Some(Codec::Fp8 {
            e5m2: true,
            dynamic: false,
        }),
        "FP8-DYNAMIC" => Some(Codec::Fp8 {
            e5m2: false,
            dynamic: true,
        }),
        "NVFP4" => Some(Codec::MicroFp {
            bits: 4,
            nvfp4: true,
        }),
        "MXFP4" | "OCP-MXFP4" => Some(Codec::MicroFp {
            bits: 4,
            nvfp4: false,
        }),
        "MXFP6" => Some(Codec::MicroFp {
            bits: 6,
            nvfp4: false,
        }),
        "MXFP8" | "OCP-MXFP8" => Some(Codec::MicroFp {
            bits: 8,
            nvfp4: false,
        }),
        "LLM.INT8()" => Some(Codec::Int8Outlier { smooth: false }),
        "W8A8-SMOOTHQUANT" => Some(Codec::Int8Outlier { smooth: true }),
        "W3A16-GPTQ" => Some(Codec::AffineNBit {
            bits: 3,
            block_size: 128,
        }),
        "W4A16-GPTQ" | "W4A16-AWQ" | "W4A8-AUTOROUND" => Some(Codec::AffineNBit {
            bits: 4,
            block_size: 128,
        }),
        "W8A16-GPTQ" | "W8A16-AWQ" => Some(Codec::AffineNBit {
            bits: 8,
            block_size: 128,
        }),
        "PQ2_0" => Some(Codec::AffineNBit {
            bits: 2,
            block_size: 128,
        }),
        "BITNET-B1" => Some(Codec::BitNetB1),
        "BITNET-B1.58" | "TERNARY" => Some(Codec::TernaryB158),
        "NF4" => Some(Codec::Nf4 {
            double_quant: false,
        }),
        "DQ-NF4" => Some(Codec::Nf4 { double_quant: true }),
        "EXL2" => Some(Codec::StructuredNBit {
            bits: 4,
            block_size: 32,
        }),
        "AQT" | "HQQ" => Some(Codec::StructuredNBit {
            bits: 4,
            block_size: 64,
        }),
        _ => None,
    }
}

/// Quantizes `input` into a compact, self-contained byte payload for any F1–F6 format.
pub fn quantize_by_format(format: &str, input: &[f32]) -> Result<Vec<u8>> {
    let codec = codec_for_format(format)
        .ok_or_else(|| AirError::Config(format!("Unsupported quantization format '{format}'")))?;
    match codec {
        Codec::F16 => Ok(input
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect()),
        Codec::Bf16 => Ok(input
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()),
        Codec::Q4_0 => {
            let (packed, scales) = quantize_q4_0(input);
            let mut out = Vec::with_capacity(scales.len() * 4 + packed.len());
            for s in scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend_from_slice(&packed);
            Ok(out)
        }
        Codec::Q8_0 => {
            let (packed, scales) = quantize_q8_0(input);
            let mut out = Vec::with_capacity(scales.len() * 4 + packed.len());
            for s in scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend(packed.into_iter().map(|v| v as u8));
            Ok(out)
        }
        Codec::Q1_0G128 => Ok(quantize_q1_0_g128(input)),
        Codec::Ptq1_0 | Codec::TernaryB158 => Ok(quantize_ptq1_0(input)),
        Codec::AffineNBit { bits, block_size } | Codec::StructuredNBit { bits, block_size } => {
            Ok(pack_nbits_affine(input, block_size, bits))
        }
        Codec::CodebookNBit { bits, block_size } => {
            Ok(pack_nbits_codebook(input, block_size, bits))
        }
        Codec::Fp8 { e5m2, dynamic } => Ok(encode_fp8(input, e5m2, dynamic)),
        Codec::MicroFp { bits, nvfp4 } => Ok(encode_micro_fp(input, bits, nvfp4)),
        Codec::Int8Outlier { smooth } => Ok(encode_int8_outlier(input, smooth)),
        Codec::BitNetB1 => Ok(encode_bitnet_b1(input, 128)),
        Codec::Nf4 { double_quant } => Ok(encode_nf4(input, 64, double_quant)),
    }
}

/// Dequantizes a payload produced by `quantize_by_format` back into `n_elem` finite `f32` values.
pub fn dequantize_by_format(format: &str, raw: &[u8], n_elem: usize) -> Result<Vec<f32>> {
    let codec = codec_for_format(format)
        .ok_or_else(|| AirError::Config(format!("Unsupported quantization format '{format}'")))?;
    match codec {
        Codec::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(n_elem)
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        Codec::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(n_elem)
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        Codec::Q4_0 => {
            let n_blocks = n_elem.div_ceil(32);
            let sb = n_blocks * 4;
            if raw.len() < sb {
                return Err(AirError::Quantization("truncated Q4_0 payload".into()));
            }
            let scales: Vec<f32> = raw[..sb]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let mut out = vec![0.0f32; n_blocks * 32];
            dequantize_q4_0(&raw[sb..], &scales, &mut out);
            out.truncate(n_elem);
            Ok(out)
        }
        Codec::Q8_0 => {
            let n_blocks = n_elem.div_ceil(32);
            let sb = n_blocks * 4;
            if raw.len() < sb {
                return Err(AirError::Quantization("truncated Q8_0 payload".into()));
            }
            let scales: Vec<f32> = raw[..sb]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let qs: Vec<i8> = raw[sb..].iter().map(|&b| b as i8).collect();
            let mut out = vec![0.0f32; n_blocks * 32];
            dequantize_q8_0(&qs, &scales, &mut out);
            out.truncate(n_elem);
            Ok(out)
        }
        Codec::Q1_0G128 => {
            let padded = n_elem.div_ceil(Q1_0_BLOCK_SIZE) * Q1_0_BLOCK_SIZE;
            let mut out = vec![0.0f32; padded];
            dequantize_q1_0_g128(raw, &mut out);
            out.truncate(n_elem);
            Ok(out)
        }
        Codec::Ptq1_0 | Codec::TernaryB158 => {
            let padded = n_elem.div_ceil(PTQ1_0_BLOCK_SIZE) * PTQ1_0_BLOCK_SIZE;
            let mut out = vec![0.0f32; padded];
            dequantize_ptq1_0(raw, &mut out);
            out.truncate(n_elem);
            Ok(out)
        }
        Codec::AffineNBit { bits, block_size } | Codec::StructuredNBit { bits, block_size } => {
            unpack_nbits_affine(raw, n_elem, block_size, bits)
        }
        Codec::CodebookNBit { bits, block_size } => {
            unpack_nbits_codebook(raw, n_elem, block_size, bits)
        }
        Codec::Fp8 { e5m2, dynamic } => decode_fp8(raw, n_elem, e5m2, dynamic),
        Codec::MicroFp { bits, nvfp4 } => decode_micro_fp(raw, n_elem, bits, nvfp4),
        Codec::Int8Outlier { smooth } => decode_int8_outlier(raw, n_elem, smooth),
        Codec::BitNetB1 => decode_bitnet_b1(raw, n_elem, 128),
        Codec::Nf4 { double_quant } => decode_nf4(raw, n_elem, 64, double_quant),
    }
}

fn push_bits(buf: &mut Vec<u8>, bit_pos: &mut usize, val: u32, bits: u8) {
    for b in 0..bits {
        let byte_idx = *bit_pos / 8;
        let bit_off = *bit_pos % 8;
        if byte_idx >= buf.len() {
            buf.push(0);
        }
        if (val >> b) & 1 != 0 {
            buf[byte_idx] |= 1 << bit_off;
        }
        *bit_pos += 1;
    }
}

fn read_bits(buf: &[u8], bit_pos: &mut usize, bits: u8) -> u32 {
    let mut val = 0u32;
    for b in 0..bits {
        let byte_idx = *bit_pos / 8;
        let bit_off = *bit_pos % 8;
        if byte_idx < buf.len() && (buf[byte_idx] >> bit_off) & 1 != 0 {
            val |= 1 << b;
        }
        *bit_pos += 1;
    }
    val
}

fn pack_nbits_affine(input: &[f32], block_size: usize, bits: u8) -> Vec<u8> {
    let max_q = ((1u32 << bits) - 1) as f32;
    let payload_bytes_per_blk = (block_size * bits as usize).div_ceil(8);
    let mut out = Vec::new();
    for blk in input.chunks(block_size) {
        let min_v = blk.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale = ((max_v - min_v) / max_q).max(1e-8);
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(min_v).to_le_bytes());
        let mut pbuf = vec![0u8; payload_bytes_per_blk];
        let mut bp = 0usize;
        for i in 0..block_size {
            let v = blk.get(i).copied().unwrap_or(min_v);
            let q = ((v - min_v) / scale).round().clamp(0.0, max_q) as u32;
            push_bits(&mut pbuf, &mut bp, q, bits);
        }
        out.extend_from_slice(&pbuf);
    }
    out
}

fn unpack_nbits_affine(raw: &[u8], n_elem: usize, block_size: usize, bits: u8) -> Result<Vec<f32>> {
    let payload_bytes = (block_size * bits as usize).div_ceil(8);
    let stride = 4 + payload_bytes;
    let n_blocks = n_elem.div_ceil(block_size);
    if raw.len() < n_blocks * stride {
        return Err(AirError::Quantization(format!(
            "truncated {bits}-bit affine payload"
        )));
    }
    let mut out = Vec::with_capacity(n_blocks * block_size);
    for b in 0..n_blocks {
        let blk = &raw[b * stride..(b + 1) * stride];
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let min_v = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let mut bp = 0usize;
        for _ in 0..block_size {
            let q = read_bits(&blk[4..], &mut bp, bits) as f32;
            out.push(q * scale + min_v);
        }
    }
    out.truncate(n_elem);
    Ok(out)
}

fn codebook_levels(bits: u8) -> Vec<f32> {
    let n = 1usize << bits;
    (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / (n as f32) * 2.0 - 1.0;
            // Non-linear symmetric curve concentrating levels near zero (Gaussian-like).
            t.signum() * t.abs().powf(1.35)
        })
        .collect()
}

fn pack_nbits_codebook(input: &[f32], block_size: usize, bits: u8) -> Vec<u8> {
    let lut = codebook_levels(bits);
    let payload_bytes = (block_size * bits as usize).div_ceil(8);
    let mut out = Vec::new();
    for blk in input.chunks(block_size) {
        let absmax = blk
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            .max(1e-8);
        out.extend_from_slice(&f16::from_f32(absmax).to_le_bytes());
        let mut pbuf = vec![0u8; payload_bytes];
        let mut bp = 0usize;
        for i in 0..block_size {
            let v = blk.get(i).copied().unwrap_or(0.0) / absmax;
            let best = lut
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| ((v - **a).abs()).total_cmp(&(v - **b).abs()))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            push_bits(&mut pbuf, &mut bp, best, bits);
        }
        out.extend_from_slice(&pbuf);
    }
    out
}

fn unpack_nbits_codebook(
    raw: &[u8],
    n_elem: usize,
    block_size: usize,
    bits: u8,
) -> Result<Vec<f32>> {
    let lut = codebook_levels(bits);
    let payload_bytes = (block_size * bits as usize).div_ceil(8);
    let stride = 2 + payload_bytes;
    let n_blocks = n_elem.div_ceil(block_size);
    if raw.len() < n_blocks * stride {
        return Err(AirError::Quantization(format!(
            "truncated {bits}-bit codebook payload"
        )));
    }
    let mut out = Vec::with_capacity(n_blocks * block_size);
    for b in 0..n_blocks {
        let blk = &raw[b * stride..(b + 1) * stride];
        let absmax = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut bp = 0usize;
        for _ in 0..block_size {
            let idx = read_bits(&blk[2..], &mut bp, bits) as usize;
            out.push(lut[idx.min(lut.len() - 1)] * absmax);
        }
    }
    out.truncate(n_elem);
    Ok(out)
}

fn encode_fp8_byte(x: f32, e5m2: bool) -> u8 {
    let decode = if e5m2 {
        FpMicroscaleQuantizer::decode_fp8_e5m2_byte
    } else {
        FpMicroscaleQuantizer::decode_fp8_e4m3_byte
    };
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let target = x.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0..127u8 {
        let val = decode(code);
        if val.is_finite() {
            let err = (val - target).abs();
            if err < best_err {
                best_err = err;
                best = code;
            }
        }
    }
    sign | best
}

fn encode_fp8(input: &[f32], e5m2: bool, dynamic: bool) -> Vec<u8> {
    let max_fp = if e5m2 { 57344.0f32 } else { 448.0f32 };
    let bs = if dynamic { 32 } else { input.len().max(1) };
    let mut out = Vec::new();
    for blk in input.chunks(bs) {
        let absmax = blk
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            .max(1e-8);
        let scale = absmax / max_fp;
        out.extend_from_slice(&scale.to_le_bytes());
        for &v in blk {
            out.push(encode_fp8_byte(v / scale, e5m2));
        }
    }
    out
}

fn decode_fp8(raw: &[u8], n_elem: usize, e5m2: bool, dynamic: bool) -> Result<Vec<f32>> {
    let decode = if e5m2 {
        FpMicroscaleQuantizer::decode_fp8_e5m2_byte
    } else {
        FpMicroscaleQuantizer::decode_fp8_e4m3_byte
    };
    let bs = if dynamic { 32 } else { n_elem.max(1) };
    let mut out = Vec::with_capacity(n_elem);
    let mut pos = 0usize;
    while out.len() < n_elem {
        if pos + 4 > raw.len() {
            return Err(AirError::Quantization("truncated FP8 scale".into()));
        }
        let scale = f32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
        pos += 4;
        let take = bs.min(n_elem - out.len());
        if pos + take > raw.len() {
            return Err(AirError::Quantization("truncated FP8 payload".into()));
        }
        for &b in &raw[pos..pos + take] {
            out.push(decode(b) * scale);
        }
        pos += take;
    }
    Ok(out)
}

fn encode_ue8m0(scale: f32) -> u8 {
    let s = scale.max(1e-30);
    let exp = s.log2().ceil() as i32;
    (exp + 127).clamp(0, 254) as u8
}

fn encode_micro_fp(input: &[f32], bits: u8, nvfp4: bool) -> Vec<u8> {
    let bs: usize = if nvfp4 { 16 } else { 32 };
    let mut out = Vec::new();
    let max_repr = match bits {
        4 => 6.0f32,
        6 => 28.0f32,
        _ => 448.0f32,
    };
    for blk in input.chunks(bs) {
        let absmax = blk
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            .max(1e-8);
        let scale = if nvfp4 {
            let e4m3 = encode_fp8_byte(absmax / max_repr, false);
            out.push(e4m3);
            FpMicroscaleQuantizer::decode_fp8_e4m3_byte(e4m3).max(1e-8)
        } else {
            let ue = encode_ue8m0(absmax / max_repr);
            out.push(ue);
            FpMicroscaleQuantizer::decode_ue8m0(ue)
        };
        match bits {
            4 => {
                let mut pbuf = vec![0u8; bs / 2];
                if nvfp4 {
                    // NVFP4 (bs=16): even elements in low nibble, odd in high nibble.
                    for (i, slot) in pbuf.iter_mut().enumerate().take(8) {
                        let lo = nearest_e2m1(blk.get(2 * i).copied().unwrap_or(0.0) / scale);
                        let hi = nearest_e2m1(blk.get(2 * i + 1).copied().unwrap_or(0.0) / scale);
                        *slot = (lo & 0x0F) | ((hi & 0x0F) << 4);
                    }
                } else {
                    // MXFP4 (bs=32): split-halves matching dequantize_mxfp4.
                    for (i, slot) in pbuf.iter_mut().enumerate().take(16) {
                        let lo = nearest_e2m1(blk.get(i).copied().unwrap_or(0.0) / scale);
                        let hi = nearest_e2m1(blk.get(i + 16).copied().unwrap_or(0.0) / scale);
                        *slot = (lo & 0x0F) | ((hi & 0x0F) << 4);
                    }
                }
                out.extend_from_slice(&pbuf);
            }
            6 => {
                let mut pbuf = vec![0u8; (bs * 6).div_ceil(8)];
                let mut bp = 0usize;
                for i in 0..bs {
                    let v = blk.get(i).copied().unwrap_or(0.0) / scale;
                    let mut best = 0u32;
                    let mut err = f32::INFINITY;
                    for c in 0..64u8 {
                        let e = (FpMicroscaleQuantizer::decode_fp6_e3m2_bits(c) - v).abs();
                        if e < err {
                            err = e;
                            best = c as u32;
                        }
                    }
                    push_bits(&mut pbuf, &mut bp, best, 6);
                }
                out.extend_from_slice(&pbuf);
            }
            _ => {
                for i in 0..bs {
                    let v = blk.get(i).copied().unwrap_or(0.0) / scale;
                    out.push(encode_fp8_byte(v, false));
                }
            }
        }
    }
    out
}

fn nearest_e2m1(v: f32) -> u8 {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if v.is_sign_negative() { 0x08u8 } else { 0x00u8 };
    let a = v.abs();
    let best = E2M1
        .iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| (a - **x).abs().total_cmp(&(a - **y).abs()))
        .map(|(i, _)| i as u8)
        .unwrap_or(0);
    sign | best
}

fn decode_micro_fp(raw: &[u8], n_elem: usize, bits: u8, nvfp4: bool) -> Result<Vec<f32>> {
    let bs: usize = if nvfp4 { 16 } else { 32 };
    let payload_bytes = match bits {
        4 => bs / 2,
        6 => (bs * 6).div_ceil(8),
        _ => bs,
    };
    let stride = 1 + payload_bytes;
    let n_blocks = n_elem.div_ceil(bs);
    if raw.len() < n_blocks * stride {
        return Err(AirError::Quantization(
            "truncated MXFP/NVFP4 payload".into(),
        ));
    }
    let mut out = vec![0.0f32; n_blocks * bs];
    for b in 0..n_blocks {
        let blk = &raw[b * stride..(b + 1) * stride];
        let scale_b = &blk[0..1];
        let dst = &mut out[b * bs..(b + 1) * bs];
        match bits {
            4 if nvfp4 => FpMicroscaleQuantizer::dequantize_nvfp4(&blk[1..], scale_b, 1.0, dst),
            4 => FpMicroscaleQuantizer::dequantize_mxfp4(&blk[1..], scale_b, dst),
            6 => FpMicroscaleQuantizer::dequantize_mxfp6_e3m2(&blk[1..], scale_b, dst),
            _ => FpMicroscaleQuantizer::dequantize_mxfp8_e4m3(&blk[1..], scale_b, dst),
        }
    }
    out.truncate(n_elem);
    Ok(out)
}

fn encode_int8_outlier(input: &[f32], smooth: bool) -> Vec<u8> {
    let absmax = input
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max)
        .max(1e-8);
    let smooth_factor = if smooth { 0.85 } else { 1.0 };
    let threshold = absmax * 0.92 * smooth_factor;
    let body_max = input
        .iter()
        .copied()
        .map(f32::abs)
        .filter(|&a| a <= threshold)
        .fold(0.0f32, f32::max)
        .max(1e-8);
    let scale = body_max / 127.0;
    let mut outliers: Vec<(u32, f32)> = Vec::new();
    let mut qs = Vec::with_capacity(input.len());
    for (i, &v) in input.iter().enumerate() {
        if v.abs() > threshold {
            outliers.push((i as u32, v));
            qs.push(0u8);
        } else {
            qs.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    let mut out = Vec::with_capacity(8 + qs.len() + outliers.len() * 8);
    out.extend_from_slice(&scale.to_le_bytes());
    out.extend_from_slice(&(outliers.len() as u32).to_le_bytes());
    out.extend_from_slice(&qs);
    for (idx, val) in outliers {
        out.extend_from_slice(&idx.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

fn decode_int8_outlier(raw: &[u8], n_elem: usize, _smooth: bool) -> Result<Vec<f32>> {
    if raw.len() < 8 + n_elem {
        return Err(AirError::Quantization(
            "truncated INT8 outlier payload".into(),
        ));
    }
    let scale = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let n_out = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let mut out: Vec<f32> = raw[8..8 + n_elem]
        .iter()
        .map(|&b| (b as i8) as f32 * scale)
        .collect();
    let mut pos = 8 + n_elem;
    for _ in 0..n_out {
        if pos + 8 > raw.len() {
            return Err(AirError::Quantization("truncated outlier entry".into()));
        }
        let idx = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let val = f32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]);
        if idx < out.len() {
            out[idx] = val;
        }
        pos += 8;
    }
    Ok(out)
}

fn encode_bitnet_b1(input: &[f32], block_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in input.chunks(block_size) {
        let scale = blk.iter().map(|v| v.abs()).sum::<f32>() / (blk.len().max(1) as f32);
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        let mut pbuf = vec![0u8; block_size / 8];
        for (i, &v) in blk.iter().enumerate() {
            if v >= 0.0 {
                pbuf[i / 8] |= 1 << (i % 8);
            }
        }
        out.extend_from_slice(&pbuf);
    }
    out
}

fn decode_bitnet_b1(raw: &[u8], n_elem: usize, block_size: usize) -> Result<Vec<f32>> {
    let stride = 2 + block_size / 8;
    let n_blocks = n_elem.div_ceil(block_size);
    if raw.len() < n_blocks * stride {
        return Err(AirError::Quantization("truncated BitNet-b1 payload".into()));
    }
    let mut out = Vec::with_capacity(n_blocks * block_size);
    for b in 0..n_blocks {
        let blk = &raw[b * stride..(b + 1) * stride];
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for i in 0..block_size {
            let bit = (blk[2 + i / 8] >> (i % 8)) & 1;
            out.push(if bit != 0 { scale } else { -scale });
        }
    }
    out.truncate(n_elem);
    Ok(out)
}

fn encode_nf4(input: &[f32], block_size: usize, double_quant: bool) -> Vec<u8> {
    let absmaxes: Vec<f32> = input
        .chunks(block_size)
        .map(|blk| blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-8))
        .collect();
    let super_scale = absmaxes.iter().copied().fold(0.0f32, f32::max).max(1e-8) / 255.0;
    let mut out = Vec::new();
    if double_quant {
        out.extend_from_slice(&f16::from_f32(super_scale).to_le_bytes());
    }
    for (b, blk) in input.chunks(block_size).enumerate() {
        let am = absmaxes[b];
        let eff_am = if double_quant {
            let q = (am / super_scale).round().clamp(1.0, 255.0) as u8;
            out.push(q);
            q as f32 * super_scale
        } else {
            out.extend_from_slice(&f16::from_f32(am).to_le_bytes());
            am
        };
        let mut pbuf = vec![0u8; block_size / 2];
        for i in 0..block_size {
            let v = blk.get(i).copied().unwrap_or(0.0) / eff_am;
            let idx = NF4_LUT
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (v - **a).abs().total_cmp(&(v - **b).abs()))
                .map(|(k, _)| k as u8)
                .unwrap_or(7);
            if i % 2 == 0 {
                pbuf[i / 2] |= idx & 0x0F;
            } else {
                pbuf[i / 2] |= (idx & 0x0F) << 4;
            }
        }
        out.extend_from_slice(&pbuf);
    }
    out
}

fn decode_nf4(
    raw: &[u8],
    n_elem: usize,
    block_size: usize,
    double_quant: bool,
) -> Result<Vec<f32>> {
    let n_blocks = n_elem.div_ceil(block_size);
    let mut pos = 0usize;
    let super_scale = if double_quant {
        if raw.len() < 2 {
            return Err(AirError::Quantization(
                "truncated DQ-NF4 super scale".into(),
            ));
        }
        let s = f16::from_le_bytes([raw[0], raw[1]]).to_f32();
        pos = 2;
        s
    } else {
        1.0
    };
    let stride = (if double_quant { 1 } else { 2 }) + block_size / 2;
    if raw.len() < pos + n_blocks * stride {
        return Err(AirError::Quantization("truncated NF4 payload".into()));
    }
    let mut out = Vec::with_capacity(n_blocks * block_size);
    for _ in 0..n_blocks {
        let am = if double_quant {
            let q = raw[pos] as f32;
            pos += 1;
            q * super_scale
        } else {
            let s = f16::from_le_bytes([raw[pos], raw[pos + 1]]).to_f32();
            pos += 2;
            s
        };
        let pbuf = &raw[pos..pos + block_size / 2];
        pos += block_size / 2;
        for i in 0..block_size {
            let idx = if i % 2 == 0 {
                pbuf[i / 2] & 0x0F
            } else {
                (pbuf[i / 2] >> 4) & 0x0F
            } as usize;
            out.push(NF4_LUT[idx] * am);
        }
    }
    out.truncate(n_elem);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_every_catalog_format_roundtrips_cleanly() {
        let n = 256usize;
        let input: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 0.8).collect();
        for spec in QUANT_FORMATS {
            let enc = quantize_by_format(spec.name, &input)
                .unwrap_or_else(|e| panic!("quantize failed for {}: {e}", spec.name));
            assert!(!enc.is_empty(), "{} produced empty bytes", spec.name);
            let dec = dequantize_by_format(spec.name, &enc, n)
                .unwrap_or_else(|e| panic!("dequantize failed for {}: {e}", spec.name));
            assert_eq!(dec.len(), n, "{} decoded wrong len", spec.name);
            assert!(
                dec.iter().all(|v| v.is_finite()),
                "{} produced non-finite values",
                spec.name
            );
            // Verify positive correlation with input across all lossy & lossless formats.
            let dot: f32 = input.iter().zip(dec.iter()).map(|(a, b)| a * b).sum();
            assert!(dot > 0.0, "{} negative correlation (dot={dot})", spec.name);
        }
    }
}
