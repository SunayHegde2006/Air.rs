//! Zero-config HuggingFace model bundle state & starter catalog for `[9] Download`.
//! Lets users search HF, pick Model -> Provider -> Quantization -> Vision (mmproj) -> MTP,
//! and download everything cleanly in one action with VRAM Fit estimates.

use air_core::model::hub::{classify_repo_files, HfFileEntry, HfModelBundle, HfRepoSummary};

/// Starter offline catalog shown immediately on `[9] Download` before live HF search.
pub fn starter_bundles() -> Vec<HfModelBundle> {
    vec![
        classify_repo_files(
            "unsloth/Qwen4-35B-A3B-GGUF",
            &[
                HfFileEntry {
                    rfilename: "Qwen4-35B-A3B-UD-IQ4_XS.gguf".into(),
                    size_bytes: Some(19_300_000_000),
                },
                HfFileEntry {
                    rfilename: "Qwen4-35B-A3B-Q4_K_M.gguf".into(),
                    size_bytes: Some(21_400_000_000),
                },
                HfFileEntry {
                    rfilename: "Qwen4-35B-A3B-Q8_0.gguf".into(),
                    size_bytes: Some(37_100_000_000),
                },
                HfFileEntry {
                    rfilename: "mmproj-BF16.gguf".into(),
                    size_bytes: Some(902_822_144),
                },
                HfFileEntry {
                    rfilename: "mmproj-F16.gguf".into(),
                    size_bytes: Some(899_283_200),
                },
                HfFileEntry {
                    rfilename: "mmproj-F32.gguf".into(),
                    size_bytes: Some(1_786_304_768),
                },
                HfFileEntry {
                    rfilename: "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf".into(),
                    size_bytes: Some(2_006_805_984),
                },
                HfFileEntry {
                    rfilename: "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf".into(),
                    size_bytes: Some(240_357_440),
                },
            ],
        ),
        classify_repo_files(
            "bartowski/Qwen3.5-9B-GGUF",
            &[
                HfFileEntry {
                    rfilename: "Qwen3.5-9B-Q4_K_M.gguf".into(),
                    size_bytes: Some(5_600_000_000),
                },
                HfFileEntry {
                    rfilename: "Qwen3.5-9B-Q8_0.gguf".into(),
                    size_bytes: Some(9_500_000_000),
                },
                HfFileEntry {
                    rfilename: "mmproj-BF16.gguf".into(),
                    size_bytes: Some(620_000_000),
                },
                HfFileEntry {
                    rfilename: "mmproj-Q8_0.gguf".into(),
                    size_bytes: Some(340_000_000),
                },
            ],
        ),
        classify_repo_files(
            "unsloth/gemma-4-26B-A4B-it-GGUF",
            &[
                HfFileEntry {
                    rfilename: "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf".into(),
                    size_bytes: Some(15_800_000_000),
                },
                HfFileEntry {
                    rfilename: "gemma-4-26B-A4B-it-Q8_0.gguf".into(),
                    size_bytes: Some(27_600_000_000),
                },
                HfFileEntry {
                    rfilename: "mmproj-BF16.gguf".into(),
                    size_bytes: Some(850_000_000),
                },
            ],
        ),
        classify_repo_files(
            "PrismML/Bonsai-2.5-27B-GGUF",
            &[
                HfFileEntry {
                    rfilename: "Bonsai-2.5-27B-PTQ1_0.gguf".into(),
                    size_bytes: Some(6_100_000_000),
                },
                HfFileEntry {
                    rfilename: "Bonsai-2.5-27B-Q1_0_g128.gguf".into(),
                    size_bytes: Some(4_100_000_000),
                },
                HfFileEntry {
                    rfilename: "Bonsai-2.5-27B-MTP-Q8_0.gguf".into(),
                    size_bytes: Some(520_000_000),
                },
            ],
        ),
        classify_repo_files(
            "ggml-org/Llama-4-Scout-17B-16E-Instruct-GGUF",
            &[
                HfFileEntry {
                    rfilename: "Llama-4-Scout-Q4_K_M.gguf".into(),
                    size_bytes: Some(10_800_000_000),
                },
                HfFileEntry {
                    rfilename: "mmproj-BF16.gguf".into(),
                    size_bytes: Some(920_000_000),
                },
            ],
        ),
    ]
}

pub fn starter_repos() -> Vec<HfRepoSummary> {
    starter_bundles()
        .into_iter()
        .map(|b| HfRepoSummary {
            repo_id: b.repo_id,
            provider: b.provider,
            model_name: b.model_name,
            downloads: 0,
            likes: 0,
        })
        .collect()
}

pub fn selected_download_files(
    bundle: &HfModelBundle,
    quant_idx: usize,
    mmproj_choice: usize, // 0 = off, 1..=len = mmproj_files[choice - 1]
    include_mtp: bool,
) -> Vec<String> {
    let mut files = Vec::new();
    if let Some(q) = bundle.quant_files.get(quant_idx) {
        files.push(q.rfilename.clone());
    }
    if mmproj_choice > 0 {
        if let Some(mm) = bundle.mmproj_files.get(mmproj_choice - 1) {
            files.push(mm.rfilename.clone());
        }
    }
    if include_mtp {
        if let Some(mtp) = bundle.mtp_files.first() {
            files.push(mtp.rfilename.clone());
        }
    }
    for s in &bundle.support_files {
        files.push(s.rfilename.clone());
    }
    files
}

pub fn selected_download_bytes(
    bundle: &HfModelBundle,
    quant_idx: usize,
    mmproj_choice: usize,
    include_mtp: bool,
) -> u64 {
    let mut total = 0u64;
    if let Some(q) = bundle.quant_files.get(quant_idx) {
        total = total.saturating_add(q.size_bytes.unwrap_or(0));
    }
    if mmproj_choice > 0 {
        if let Some(mm) = bundle.mmproj_files.get(mmproj_choice - 1) {
            total = total.saturating_add(mm.size_bytes.unwrap_or(0));
        }
    }
    if include_mtp {
        if let Some(mtp) = bundle.mtp_files.first() {
            total = total.saturating_add(mtp.size_bytes.unwrap_or(0));
        }
    }
    total
}
