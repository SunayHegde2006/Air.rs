use air_core::types::{DType, DeviceKind, Phase};
use air_uqe::FamilyId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKernel {
    FlashAttention3,
    FlashAttention2,
    FlashDecodingPlusPlus,
    FlashDecoding,
    MetalTiledAttention,
    MetalPagedAttention,
    WgpuAttention,
    CpuTiledAttention,
}

/// Selects the attention kernel by `Phase` and `DeviceKind`.
/// Used across `Mixer::Sdpa`, `Mixer::SlidingWindow`, and post-indexer `Mixer::LearnedSparse`.
pub fn select_attention_kernel(phase: Phase, device_kind: DeviceKind) -> AttentionKernel {
    match (phase, device_kind) {
        (Phase::Prefill, DeviceKind::Cuda { compute_capability }) if compute_capability >= 90 => {
            AttentionKernel::FlashAttention3
        }
        (Phase::Prefill, DeviceKind::Cuda { compute_capability }) if compute_capability >= 75 => {
            AttentionKernel::FlashAttention2
        }
        (Phase::Decode, DeviceKind::Cuda { compute_capability }) if compute_capability >= 75 => {
            AttentionKernel::FlashDecodingPlusPlus
        }
        (Phase::Prefill, DeviceKind::Rocm) => AttentionKernel::FlashAttention2,
        (Phase::Decode, DeviceKind::Rocm) => AttentionKernel::FlashDecoding,
        (Phase::Prefill, DeviceKind::Metal) => AttentionKernel::MetalTiledAttention,
        (Phase::Decode, DeviceKind::Metal) => AttentionKernel::MetalPagedAttention,
        (_, DeviceKind::Cpu) => AttentionKernel::CpuTiledAttention,
        _ => AttentionKernel::WgpuAttention,
    }
}

#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmKernel {
    WarpSpecializedGemm,
    StandardGemm,
    PrefillTensorCoreGemm,
    PrefillTensorCoreV2Gemm,
    PrefillTensorCoreV3Gemm,
    WgpuGemm,
    CpuGemm,
}

/// Selects the GEMM execution path by `Phase` and `DeviceKind`.
/// Quantized weight decoding dispatches through `select_gemm_family`:
/// - `Q1_0_g128`, `PTQ1_0`, `PQ2_0`, `BitNetB158`, `Ternary`, `NF4` -> `FamilyId::F5`
/// - `NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `FP8_E4M3`, `FP8_E5M2` -> `FamilyId::F3`
pub fn select_gemm_kernel(phase: Phase, device_kind: DeviceKind) -> GemmKernel {
    match (phase, device_kind) {
        (Phase::Prefill, DeviceKind::Cuda { compute_capability }) if compute_capability >= 80 => {
            GemmKernel::PrefillTensorCoreV3Gemm
        }
        (Phase::Decode, DeviceKind::Cuda { compute_capability }) if compute_capability >= 80 => {
            GemmKernel::WarpSpecializedGemm
        }
        (_, DeviceKind::Cuda { .. }) => GemmKernel::StandardGemm,
        (_, DeviceKind::Cpu) => GemmKernel::CpuGemm,
        _ => GemmKernel::WgpuGemm,
    }
}

/// Maps `DType` to its UQE kernel family (`FamilyId`).
pub fn select_gemm_family(dtype: DType) -> FamilyId {
    match dtype {
        DType::Q1_0
        | DType::Q1_0_g128
        | DType::PTQ1_0
        | DType::PQ2_0
        | DType::TQ1_0
        | DType::TQ2_0
        | DType::BitNetB158
        | DType::Ternary
        | DType::NF4 => FamilyId::F5,
        DType::NVFP4
        | DType::MXFP4
        | DType::MXFP6
        | DType::MXFP8
        | DType::FP8_E4M3
        | DType::FP8_E5M2 => FamilyId::F3,
        DType::IQ1_S
        | DType::IQ1_M
        | DType::IQ2_XXS
        | DType::IQ3_XXS
        | DType::IQ4_XS
        | DType::IQ4_NL => FamilyId::F2,
        _ => FamilyId::F1,
    }
}

pub fn create_decode_gemm(compute_capability: (u32, u32)) -> GemmKernel {
    if compute_capability >= (8, 0) {
        GemmKernel::WarpSpecializedGemm
    } else {
        GemmKernel::StandardGemm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use air_core::arch::primitives::Mixer;

    #[test]
    fn test_attention_and_gemm_dispatch() {
        assert_eq!(
            select_attention_kernel(
                Phase::Prefill,
                DeviceKind::Cuda {
                    compute_capability: 90
                }
            ),
            AttentionKernel::FlashAttention3
        );
        assert_eq!(
            select_attention_kernel(
                Phase::Prefill,
                DeviceKind::Cuda {
                    compute_capability: 86
                }
            ),
            AttentionKernel::FlashAttention2
        );
        assert_eq!(
            select_attention_kernel(
                Phase::Decode,
                DeviceKind::Cuda {
                    compute_capability: 86
                }
            ),
            AttentionKernel::FlashDecodingPlusPlus
        );
        assert_eq!(
            select_attention_kernel(Phase::Decode, DeviceKind::Cpu),
            AttentionKernel::CpuTiledAttention
        );

        assert_eq!(
            select_gemm_kernel(
                Phase::Prefill,
                DeviceKind::Cuda {
                    compute_capability: 86
                }
            ),
            GemmKernel::PrefillTensorCoreV3Gemm
        );
        assert_eq!(
            select_gemm_kernel(
                Phase::Decode,
                DeviceKind::Cuda {
                    compute_capability: 86
                }
            ),
            GemmKernel::WarpSpecializedGemm
        );
        assert_eq!(create_decode_gemm((8, 6)), GemmKernel::WarpSpecializedGemm);
        assert_eq!(create_decode_gemm((7, 5)), GemmKernel::StandardGemm);

        // Ensure Mixer variants used by attention dispatch remain distinct.
        let _ = (
            Mixer::Sdpa,
            Mixer::SlidingWindow { window: 4096 },
            Mixer::LearnedSparse {
                indexer_dim: 128,
                top_k: 2048,
            },
        );
    }

    #[test]
    fn test_quant_family_routing() {
        for dtype in [
            DType::PTQ1_0,
            DType::Q1_0_g128,
            DType::PQ2_0,
            DType::BitNetB158,
        ] {
            assert_eq!(select_gemm_family(dtype), FamilyId::F5);
        }
        for dtype in [
            DType::NVFP4,
            DType::MXFP4,
            DType::MXFP6,
            DType::MXFP8,
            DType::FP8_E4M3,
            DType::FP8_E5M2,
        ] {
            assert_eq!(select_gemm_family(dtype), FamilyId::F3);
        }
        for dtype in [DType::IQ1_S, DType::IQ2_XXS, DType::IQ3_XXS, DType::IQ4_XS] {
            assert_eq!(select_gemm_family(dtype), FamilyId::F2);
        }
        assert_eq!(select_gemm_family(DType::Q4_K_M), FamilyId::F1);
        assert_eq!(air_uqe::map_format("PTQ1_0"), FamilyId::F5);
        assert_eq!(air_uqe::map_format("Q1_0_g128"), FamilyId::F5);
        assert_eq!(air_uqe::map_format("NVFP4"), FamilyId::F3);
        assert_eq!(air_uqe::map_format("MXFP8"), FamilyId::F3);
    }
}
