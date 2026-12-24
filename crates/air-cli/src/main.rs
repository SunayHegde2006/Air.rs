mod bench;
mod cli;
mod system;
mod tui;

use air_core::arch::primitives::{resolve_model_type, unwrap_text_config};
use air_core::error::{AirError, Result};
use air_core::model::safetensors::parse_safetensors_auto;
use air_core::model::{GgufFile, GgufValue, ModelHub};
use air_core::ops::forward::PoolingKind;
use air_core::text::chat_template::{ChatMessage, ChatTemplateFormatter};
use air_core::tokenizer::{load_hf_tokenizer, Tokenizer};
use air_core::types::TokenId;
use air_engine::fsm_grammar::FsmGrammarEngine;
use air_engine::pipeline::{load_safetensors_weights, ExecutionEngine};
use air_engine::sampler::{Sampler, SamplingParams};
use air_engine::speculative::{
    auto_select_strategy, DFlash2Strategy, DFlashStrategy, DSparkStrategy, Eagle2Strategy,
    Eagle3Strategy, LookaheadStrategy, MedusaStrategy, MtpStrategy, NgramStrategy,
    SpeculativeStrategy,
};
use air_hal::cuda::ffi::device_query;
use air_hal::cuda::{CudaKernelLoader, PtxKernelBundle};
use air_mie::audio::AudioSpectrogramExtractor;
use air_mie::image_decode::decode_image_to_square_rgb;
use air_mie::neural_towers::VisionTower;
use air_mie::video::VideoProcessor;
use air_mie::vision::VisionPatchExtractor;
use air_server::{start_server_with_config, ServerConfig};
use air_uqe::affine_block::{quantize_q4_0, quantize_q8_0};
use air_uqe::{dequantize_gguf_tensor, quantize_ptq1_0, quantize_q1_0_g128};
use bench::run_benchmark;
use clap::Parser;
use cli::{Cli, Commands};
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use system::profile_system;
use tui::TerminalUi;

fn detect_dir_model_type(dir: &Path) -> String {
    fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| {
            v.as_object().map(|root| {
                let (text, root) = unwrap_text_config(root);
                resolve_model_type(text, root)
            })
        })
        .unwrap_or_else(|| "auto".to_string())
}

fn find_uqe_manifest(dir: &Path) -> Option<PathBuf> {
    fs::read_dir(dir).ok()?.flatten().find_map(|e| {
        let p = e.path();
        let is_uqe = p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".uqe.json"));
        is_uqe.then_some(p)
    })
}

pub(crate) struct LoadedModel {
    pub engine: ExecutionEngine,
    pub tokenizer: Option<Box<dyn Tokenizer>>,
    pub chat_model_type: String,
}

pub(crate) fn load_engine_and_tokenizer(model_str: &str) -> Result<LoadedModel> {
    load_engine_and_tokenizer_inner(model_str, true)
}

pub(crate) fn load_engine_and_tokenizer_quiet(model_str: &str) -> Result<LoadedModel> {
    load_engine_and_tokenizer_inner(model_str, false)
}

fn load_engine_and_tokenizer_inner(model_str: &str, verbose: bool) -> Result<LoadedModel> {
    let model_path = Path::new(model_str);
    if !model_path.exists() {
        return Err(AirError::Config(format!(
            "Model path '{}' not found",
            model_str
        )));
    }
    if model_path.is_dir() {
        let tokenizer = load_hf_tokenizer(model_path);
        match ExecutionEngine::from_model_dir(model_path) {
            Ok(engine) => Ok(LoadedModel {
                engine,
                tokenizer,
                chat_model_type: detect_dir_model_type(model_path),
            }),
            Err(orig_err) => {
                if let Some(uqe_path) = find_uqe_manifest(model_path) {
                    let (engine, chat_model_type) = ExecutionEngine::from_uqe_manifest(&uqe_path)?;
                    Ok(LoadedModel {
                        engine,
                        tokenizer,
                        chat_model_type,
                    })
                } else {
                    Err(orig_err)
                }
            }
        }
    } else if model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let gguf = GgufFile::open(model_path)?;
        if verbose {
            println!(
                "Loaded GGUF v{} ({} tensors, {} metadata keys)",
                gguf.version, gguf.tensor_count, gguf.kv_count
            );
        }
        let chat_model_type = match gguf.metadata.get("general.architecture") {
            Some(GgufValue::String(s)) => s.clone(),
            _ => "llama".to_string(),
        };
        let tokenizer = gguf.extract_tokenizer();
        let mut engine = ExecutionEngine::from_gguf_packed(model_path)?;
        engine.load_placement_overrides_default();
        Ok(LoadedModel {
            engine,
            tokenizer,
            chat_model_type,
        })
    } else if model_str.ends_with(".uqe.json") {
        let (engine, chat_model_type) = ExecutionEngine::from_uqe_manifest(model_path)?;
        let tokenizer = model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .and_then(load_hf_tokenizer);
        Ok(LoadedModel {
            engine,
            tokenizer,
            chat_model_type,
        })
    } else {
        Err(AirError::Config(format!(
            "Unsupported model path '{}': expected directory (safetensors), .gguf, or .uqe.json file",
            model_str
        )))
    }
}

pub(crate) fn select_speculative(
    name: &str,
    hidden_dim: usize,
    vocab_size: usize,
    has_mtp: bool,
) -> Result<Box<dyn SpeculativeStrategy>> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => {
            let free_vram = device_query(0)
                .map(|p| p.total_vram_bytes)
                .unwrap_or(4 * 1024 * 1024 * 1024);
            Ok(auto_select_strategy(free_vram, has_mtp, hidden_dim))
        }
        "eagle" | "eagle2" => Ok(Box::new(Eagle2Strategy::new(4))),
        "eagle3" => Ok(Box::new(Eagle3Strategy::with_dims(
            4, hidden_dim, vocab_size,
        ))),
        "dspark" => Ok(Box::new(DSparkStrategy::with_dims(
            4, hidden_dim, vocab_size,
        ))),
        "dflash" => Ok(Box::new(DFlashStrategy::with_dims(
            4, hidden_dim, vocab_size,
        ))),
        "dflash2" => Ok(Box::new(DFlash2Strategy::with_dims(
            4, hidden_dim, vocab_size, 4,
        ))),
        "mtp" => Ok(Box::new(MtpStrategy::with_dims(4, hidden_dim, vocab_size))),
        "medusa" => Ok(Box::new(MedusaStrategy::with_dims(
            4, hidden_dim, vocab_size,
        ))),
        "lookahead" => Ok(Box::new(LookaheadStrategy::new(5, 16))),
        "ngram" => Ok(Box::new(NgramStrategy::new(3))),
        other => Err(AirError::Config(format!(
            "Unknown speculative strategy '{other}'"
        ))),
    }
}

fn decode_pcm_audio(raw: &[u8]) -> Result<(usize, Vec<f32>)> {
    if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
        let mut pos = 12usize;
        let mut sample_rate = 16_000usize;
        let mut channels = 1usize;
        let mut bits_per_sample = 16usize;
        let mut audio_format = 1u16;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= raw.len() {
            let id = &raw[pos..pos + 4];
            let sz = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(sz).min(raw.len());
            let body = &raw[body_start..body_end];
            if id == b"fmt " && body.len() >= 16 {
                audio_format = u16::from_le_bytes([body[0], body[1]]);
                channels = u16::from_le_bytes([body[2], body[3]]).max(1) as usize;
                sample_rate =
                    u32::from_le_bytes([body[4], body[5], body[6], body[7]]).max(1) as usize;
                bits_per_sample = u16::from_le_bytes([body[14], body[15]]) as usize;
            } else if id == b"data" {
                data_slice = Some(body);
                break;
            }
            pos = body_start.saturating_add(sz + (sz & 1));
        }

        let payload =
            data_slice.ok_or_else(|| AirError::Mie("WAV file missing data chunk".into()))?;
        let mut mono = Vec::new();
        if audio_format == 3 && bits_per_sample == 32 {
            let floats: Vec<f32> = payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            for frame in floats.chunks(channels) {
                mono.push(frame.iter().sum::<f32>() / frame.len() as f32);
            }
        } else if bits_per_sample == 16 {
            let ints: Vec<f32> = payload
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                .collect();
            for frame in ints.chunks(channels) {
                mono.push(frame.iter().sum::<f32>() / frame.len() as f32);
            }
        } else {
            return Err(AirError::Mie(format!(
                "Unsupported WAV encoding format={audio_format}, bits={bits_per_sample}"
            )));
        }
        if mono.is_empty() {
            return Err(AirError::Mie("WAV data chunk contains zero samples".into()));
        }
        if mono.len() < air_mie::audio::WIN_LENGTH {
            mono.resize(air_mie::audio::WIN_LENGTH, 0.0);
        }
        return Ok((sample_rate, mono));
    }

    let mut samples: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
        .collect();
    if samples.is_empty() {
        return Err(AirError::Mie("Audio file contains zero PCM samples".into()));
    }
    if samples.len() < air_mie::audio::WIN_LENGTH {
        samples.resize(air_mie::audio::WIN_LENGTH, 0.0);
    }
    Ok((16_000, samples))
}

fn quantize_feature_tokens(features: &[f32], max_tokens: usize, vocab_offset: u32) -> Vec<TokenId> {
    if features.is_empty() || max_tokens == 0 {
        return Vec::new();
    }
    let chunk_size = features.len().div_ceil(max_tokens).max(1);
    features
        .chunks(chunk_size)
        .take(max_tokens)
        .map(|blk| {
            let energy = blk.iter().map(|v| v.abs()).sum::<f32>() / blk.len() as f32;
            let code = (energy * 97.0).round() as u32 % 127;
            vocab_offset + code + 1
        })
        .collect()
}

pub(crate) fn ingest_multimodal(
    image: Option<&str>,
    audio: Option<&str>,
    video: Option<&str>,
) -> Result<Vec<TokenId>> {
    ingest_multimodal_inner(image, audio, video, true)
}

pub(crate) fn ingest_multimodal_quiet(
    image: Option<&str>,
    audio: Option<&str>,
    video: Option<&str>,
) -> Result<Vec<TokenId>> {
    ingest_multimodal_inner(image, audio, video, false)
}

fn ingest_multimodal_inner(
    image: Option<&str>,
    audio: Option<&str>,
    video: Option<&str>,
    verbose: bool,
) -> Result<Vec<TokenId>> {
    let mut extra_tokens = Vec::new();
    if let Some(img_path) = image {
        let raw = fs::read(img_path)?;
        let patch_size = 14usize;
        let side = 28usize;
        let rgb = decode_image_to_square_rgb(&raw, side)?;
        let extractor = VisionPatchExtractor::new(patch_size, side);
        let patches = extractor.extract_patches_rgb(&rgb, side, side)?;
        let chunk_count = patches.chunks(512).count();
        if verbose {
            println!(
                "Vision ingested '{}': {} floats across {} chunk(s)",
                img_path,
                patches.len(),
                chunk_count
            );
        }
        extra_tokens.extend(quantize_feature_tokens(&patches, 4, 0));
    }
    if let Some(aud_path) = audio {
        let raw = fs::read(aud_path)?;
        let (sample_rate, pcm) = decode_pcm_audio(&raw)?;
        let mel = AudioSpectrogramExtractor::new(sample_rate, 40).pcm_to_log_mel(&pcm)?;
        if verbose {
            println!(
                "Audio ingested '{}' ({} Hz): {} log-mel features",
                aud_path,
                sample_rate,
                mel.len()
            );
        }
        extra_tokens.extend(quantize_feature_tokens(&mel, 4, 128));
    }
    if let Some(vid_path) = video {
        let raw = fs::read(vid_path)?;
        let side = 28usize;
        let frame_bytes = side * side * 3;
        let frames_in: Vec<Vec<u8>> = if raw.starts_with(b"P6") || raw.starts_with(b"BM") {
            vec![decode_image_to_square_rgb(&raw, side)?]
        } else if raw.len() >= frame_bytes {
            raw.chunks_exact(frame_bytes)
                .take(4)
                .map(|c| c.to_vec())
                .collect()
        } else {
            return Err(AirError::Mie(format!(
                "Video buffer '{}' too small: expected >= {} bytes, got {}",
                vid_path,
                frame_bytes,
                raw.len()
            )));
        };
        let vp = VideoProcessor::new(14, side, 4);
        let frames = vp.process_keyframes(&frames_in, side, side)?;
        if verbose {
            println!(
                "Video ingested '{}': {} keyframe(s)",
                vid_path,
                frames.len()
            );
        }
        for f in &frames {
            extra_tokens.extend(quantize_feature_tokens(f, 2, 256));
        }
    }
    Ok(extra_tokens)
}

pub(crate) fn parse_input_tokens(
    input: &str,
    tokenizer: Option<&dyn Tokenizer>,
    vocab_size: usize,
) -> Result<Vec<TokenId>> {
    if let Some(tok) = tokenizer {
        let ids = tok.encode(input, true)?;
        if !ids.is_empty() {
            return Ok(ids);
        }
    }
    if input.contains(',')
        || input
            .trim()
            .chars()
            .all(|c| c.is_ascii_digit() || c == ',' || c == ' ')
    {
        let parsed: std::result::Result<Vec<TokenId>, _> = input
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<TokenId>())
            .collect();
        if let Ok(ids) = parsed {
            if !ids.is_empty() {
                return Ok(ids
                    .into_iter()
                    .map(|t| t % (vocab_size.max(1) as u32))
                    .collect());
            }
        }
    }
    Ok(input
        .bytes()
        .take(256)
        .map(|b| (b as u32 + 1) % (vocab_size.max(1) as u32))
        .collect())
}

pub(crate) fn run_quantize_with_progress<F>(
    input: &str,
    output: &str,
    format: &str,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<(usize, usize, String)>
where
    F: FnMut(&str, usize, usize),
{
    let in_path = Path::new(input);
    let out_path = Path::new(output);
    let spec = air_uqe::find_format_spec(format).ok_or_else(|| {
        AirError::Config(format!(
            "Unsupported quantize format '{format}'; see '3 Quantize' TUI or air_uqe::QUANT_FORMATS ({} formats across F1–F6)",
            air_uqe::QUANT_FORMATS.len()
        ))
    })?;
    let fmt = spec.name.to_string();
    let block_align = spec.block_size.max(1);

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut embedded_config: Option<serde_json::Value> = None;
    if in_path.is_dir() {
        if let Ok(cfg_raw) = fs::read_to_string(in_path.join("config.json")) {
            embedded_config = serde_json::from_str(&cfg_raw).ok();
        }
        let st = parse_safetensors_auto(in_path)
            .map_err(|e| AirError::Other(format!("safetensors load failed: {e}")))?;
        let store = load_safetensors_weights(&st, None)?;
        for info in &st.tensors {
            if let Some((shape, data)) = store.get(&info.name) {
                tensors.push((info.name.clone(), shape.to_vec(), data.to_vec()));
            }
        }
    } else if in_path.is_file() {
        let gguf = GgufFile::open(in_path)?;
        let names: Vec<String> = gguf.tensors.keys().cloned().collect();
        for name in names {
            let info = &gguf.tensors[&name];
            let shape: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();
            let data = gguf.read_tensor_f32_with(&name, dequantize_gguf_tensor)?;
            tensors.push((name, shape, data));
        }
    } else {
        return Err(AirError::Config(format!(
            "Input path '{input}' does not exist"
        )));
    }

    let total_tensors = tensors.len();
    let mut out_bytes = Vec::new();
    let mut manifest = Vec::new();
    for (idx, (name, shape, data)) in tensors.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(AirError::Other("Quantization cancelled".into()));
        }
        on_progress(name, idx + 1, total_tensors);
        let mut padded = data.clone();
        let rem = padded.len() % block_align;
        if rem != 0 {
            padded.resize(padded.len() + (block_align - rem), 0.0);
        }
        let qbytes = match fmt.as_str() {
            "Q4_0" => {
                let (packed, scales) = quantize_q4_0(&padded);
                let mut buf = Vec::with_capacity(scales.len() * 4 + packed.len());
                for s in scales {
                    buf.extend_from_slice(&s.to_le_bytes());
                }
                buf.extend_from_slice(&packed);
                buf
            }
            "Q8_0" => {
                let (packed, scales) = quantize_q8_0(&padded);
                let mut buf = Vec::with_capacity(scales.len() * 4 + packed.len());
                for s in scales {
                    buf.extend_from_slice(&s.to_le_bytes());
                }
                buf.extend(packed.into_iter().map(|q| q as u8));
                buf
            }
            "Q1_0_g128" | "Q1_0" => quantize_q1_0_g128(&padded),
            "PTQ1_0" => quantize_ptq1_0(&padded),
            other => air_uqe::quantize_by_format(other, &padded)?,
        };
        let offset = out_bytes.len();
        let byte_len = qbytes.len();
        out_bytes.extend_from_slice(&qbytes);
        manifest.push(serde_json::json!({
            "name": name,
            "shape": shape,
            "orig_len": data.len(),
            "padded_len": padded.len(),
            "format": fmt,
            "offset": offset,
            "bytes": byte_len,
        }));
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, &out_bytes)?;
    let meta_path = out_path.with_extension("uqe.json");
    let weights_file = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.bin");
    let mut root_meta = serde_json::json!({
        "format": fmt,
        "weights_file": weights_file,
        "tensor_count": manifest.len(),
        "total_bytes": out_bytes.len(),
        "tensors": manifest,
    });
    if let Some(cfg) = embedded_config {
        if let Some(obj) = root_meta.as_object_mut() {
            obj.insert("config".to_string(), cfg);
        }
    }
    let meta_json =
        serde_json::to_string_pretty(&root_meta).map_err(|e| AirError::Other(e.to_string()))?;
    fs::write(&meta_path, meta_json)?;
    Ok((
        tensors.len(),
        out_bytes.len(),
        meta_path.display().to_string(),
    ))
}

fn run_quantize_cmd(input: &str, output: &str, format: &str) -> Result<()> {
    let (count, bytes, meta_path) =
        run_quantize_with_progress(input, output, format, None, |_, _, _| {})?;
    println!(
        "Quantized {count} tensors ({bytes} bytes) in {} -> {output} (manifest: {meta_path})",
        format.to_ascii_uppercase()
    );
    Ok(())
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let command = match cli.command {
        Some(cmd) => cmd,
        None if !cli.no_tui && std::io::stdout().is_terminal() => {
            tui::run_tui(None)?;
            return Ok(());
        }
        None => {
            tracing_subscriber::fmt::init();
            println!(
                "Air.rs v{} — run `air-rs tui` on a TTY or `air-rs --help` for subcommands.",
                env!("CARGO_PKG_VERSION")
            );
            return Ok(());
        }
    };
    if !matches!(command, Commands::Tui { .. }) {
        tracing_subscriber::fmt::init();
    }

    match command {
        Commands::Tui { model } => {
            tui::run_tui(model)?;
        }
        Commands::Run {
            model,
            prompt,
            system,
            temperature,
            top_k,
            top_p,
            max_tokens,
            json_schema,
            backend,
            speculative,
            draft_model,
            image,
            mmproj,
            audio,
            video,
        } => {
            let LoadedModel {
                mut engine,
                tokenizer,
                chat_model_type,
            } = load_engine_and_tokenizer(&model)?;
            let hidden_dim = engine.forward_engine().config.hidden_size;
            let vocab_size = engine.forward_engine().config.vocab_size;
            let strat = select_speculative(&speculative, hidden_dim, vocab_size, false)?;
            println!(
                "Air.rs v{} — Loaded '{}' (vocab={}, hidden={}, speculative={})",
                env!("CARGO_PKG_VERSION"),
                model,
                engine.forward_engine().config.vocab_size,
                hidden_dim,
                strat.name()
            );
            engine.set_speculative_strategy(strat);
            if let Some(ref draft_path) = draft_model {
                match engine.load_draft_checkpoint(Path::new(draft_path)) {
                    Ok(true) => println!("Loaded trained draft weights from '{draft_path}'"),
                    Ok(false) => {
                        println!("Note: no matching draft tensors found in '{draft_path}'; using default head.")
                    }
                    Err(e) => return Err(e.into()),
                }
            }

            let mut params = SamplingParams {
                temperature,
                top_k,
                top_p,
                ..Default::default()
            };
            if let Some(schema) = json_schema {
                let mut fsm = FsmGrammarEngine::new(engine.forward_engine().config.vocab_size);
                fsm.set_json_schema(&schema);
                engine.set_sampler(Sampler::with_grammar(params.clone(), fsm));
            } else {
                engine.sampler_mut().params = params.clone();
            }

            let mut vision_embeds: Option<(Vec<f32>, usize)> = None;
            let mm_tokens =
                ingest_multimodal(image.as_deref(), audio.as_deref(), video.as_deref())?;
            if let Some(ref img_path) = image {
                let model_path = Path::new(&model);
                let mut vit_loaded: Option<VisionTower> = None;

                // 1) Explicit --mmproj <file.gguf> or auto-discovered mmproj-*.gguf sidecar (prefers Q8_0 -> BF16 -> F16)
                let mmproj_candidate = mmproj.as_deref().map(PathBuf::from).or_else(|| {
                    let dir = if model_path.is_dir() {
                        model_path
                    } else {
                        model_path.parent()?
                    };
                    let entries: Vec<PathBuf> = fs::read_dir(dir)
                        .ok()?
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            let n = p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            n.starts_with("mmproj") && n.ends_with(".gguf")
                        })
                        .collect();
                    for pref in ["q8_0", "bf16", "f16", "f32"] {
                        if let Some(hit) = entries.iter().find(|p| {
                            p.file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("")
                                .to_ascii_lowercase()
                                .contains(pref)
                        }) {
                            return Some(hit.clone());
                        }
                    }
                    entries.into_iter().next()
                });
                if let Some(ref mp) = mmproj_candidate {
                    if let Ok(gguf) = GgufFile::open(mp) {
                        if let Ok(Some(vit)) = VisionTower::from_gguf(&gguf) {
                            println!(
                                "VisionTower loaded from '{}' ({}, {:.2} MiB packed)",
                                mp.display(),
                                vit.weight_dtype_label(),
                                vit.weight_bytes() as f64 / (1024.0 * 1024.0)
                            );
                            vit_loaded = Some(vit);
                        }
                    }
                }

                // 2) Fallback: embedded SafeTensors visual.* / vision_tower.* / vision_model.* weights
                if vit_loaded.is_none() {
                    let st_target = if model_path.is_dir() {
                        let single = model_path.join("model.safetensors");
                        if single.exists() {
                            Some(single)
                        } else {
                            let idx = model_path.join("model.safetensors.index.json");
                            idx.exists().then_some(idx)
                        }
                    } else if model_path.extension().and_then(|e| e.to_str()) == Some("safetensors")
                    {
                        Some(model_path.to_path_buf())
                    } else {
                        None
                    };
                    if let Some(st_path) = st_target {
                        if let Ok(st_model) = parse_safetensors_auto(&st_path) {
                            if let Ok(Some(vit)) = VisionTower::from_safetensors(&st_model) {
                                vit_loaded = Some(vit);
                            }
                        }
                    }
                }

                if let Some(vit) = vit_loaded {
                    let side = 28usize;
                    let patch_size = ((vit.patch_dim / 3) as f64).sqrt().round() as usize;
                    if patch_size > 0 && side.is_multiple_of(patch_size) {
                        if let Ok(raw) = fs::read(img_path) {
                            if let Ok(rgb) = decode_image_to_square_rgb(&raw, side) {
                                let num_p = (side / patch_size) * (side / patch_size);
                                if let Ok(patches) = VisionPatchExtractor::new(patch_size, side)
                                    .extract_patches_rgb(&rgb, side, side)
                                {
                                    if let Ok(v_embeds) = vit.forward(&patches, num_p) {
                                        let vis_toks = v_embeds.len() / vit.out_dim.max(1);
                                        if vit.out_dim == hidden_dim && vis_toks > 0 {
                                            println!(
                                                "VisionTower encoded {vis_toks} continuous image token(s) ({hidden_dim}d, {})",
                                                vit.weight_dtype_label()
                                            );
                                            vision_embeds = Some((v_embeds, vis_toks));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let use_cuda = match backend.to_ascii_lowercase().as_str() {
                "cuda" => true,
                "cpu" => false,
                "auto" => device_query(0).is_ok(),
                other => {
                    println!("Backend '{other}' requested; routing through ArchForwardEngine.");
                    false
                }
            };

            if use_cuda {
                if let Ok(props) = device_query(0) {
                    println!(
                        "CUDA backend active: {} (CC {}.{}, {} SMs)",
                        props.name,
                        props.compute_capability.0,
                        props.compute_capability.1,
                        props.sm_count
                    );
                }
                let _ = PtxKernelBundle::load();
                let _ = CudaKernelLoader::load_default();
            }

            if let Some(ref p) = prompt {
                let looks_like_ids = tokenizer.is_none()
                    && !p.trim().is_empty()
                    && p.trim()
                        .chars()
                        .all(|c| c.is_ascii_digit() || c == ',' || c == ' ');
                let full_prompt = if looks_like_ids {
                    p.clone()
                } else {
                    ChatTemplateFormatter::format_for_model(
                        &chat_model_type,
                        &[ChatMessage {
                            role: "user".to_string(),
                            content: p.clone(),
                        }],
                        system.as_deref().filter(|s| !s.is_empty()),
                    )?
                };
                let mut history = parse_input_tokens(
                    &full_prompt,
                    tokenizer.as_deref(),
                    engine.forward_engine().config.vocab_size,
                )?;
                for mt in mm_tokens {
                    history.push(mt % engine.forward_engine().config.vocab_size.max(1) as u32);
                }
                if history.is_empty() {
                    history.push(1);
                }
                params.temperature = temperature;
                let t0 = Instant::now();
                let mut generated = Vec::with_capacity(max_tokens);
                if let Some((v_embeds, vis_toks)) = vision_embeds {
                    let t_embeds = engine.forward_engine().embed_tokens(&history)?;
                    let mut fused = Vec::with_capacity(v_embeds.len() + t_embeds.len());
                    fused.extend_from_slice(&v_embeds);
                    fused.extend_from_slice(&t_embeds);
                    let total_len = vis_toks + history.len();
                    let mut logits = engine
                        .forward_engine()
                        .forward_logits_with_embeds(&fused, total_len)?;
                    let v = engine.forward_engine().config.vocab_size;
                    let row = &mut logits[(total_len - 1) * v..total_len * v];
                    engine.sampler_mut().params = params.clone();
                    let first = engine.sampler_mut().sample_next(row, &history);
                    history.push(first);
                    generated.push(first);
                }
                while generated.len() < max_tokens {
                    let tok = engine.step(&mut history, &params)?;
                    generated.push(tok);
                    if tokenizer.as_deref().and_then(|t| t.eos_token_id()) == Some(tok) {
                        break;
                    }
                }
                let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                let out_str = if let Some(tok) = tokenizer.as_deref() {
                    tok.decode(&generated)
                        .unwrap_or_else(|_| format!("{generated:?}"))
                } else {
                    generated
                        .iter()
                        .map(|t| format!("token_{t}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                println!("Response: {out_str}");
                println!(
                    "[Generated {} tokens in {:.3}s ({:.2} tok/s)]",
                    generated.len(),
                    elapsed,
                    generated.len() as f64 / elapsed
                );
                std::io::stdout().flush()?;
            } else {
                TerminalUi::run_interactive_session(
                    &model,
                    &chat_model_type,
                    &mut engine,
                    tokenizer.as_deref(),
                    system.as_deref(),
                    &params,
                    max_tokens,
                )?;
            }
        }
        Commands::Embed {
            model,
            input,
            pooling,
            no_normalize,
        } => {
            let LoadedModel {
                mut engine,
                tokenizer,
                ..
            } = load_engine_and_tokenizer(&model)?;
            let pool = match pooling.to_ascii_lowercase().as_str() {
                "mean" => PoolingKind::Mean,
                "cls" => PoolingKind::Cls,
                "last" => PoolingKind::Last,
                other => return Err(format!("Invalid pooling mode '{other}'").into()),
            };
            let tokens = parse_input_tokens(
                &input,
                tokenizer.as_deref(),
                engine.forward_engine().config.vocab_size,
            )?;
            let emb = engine.embed(&tokens, pool, !no_normalize)?;
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "dim": emb.len(),
                    "norm": norm,
                    "embedding": emb,
                }))?
            );
        }
        Commands::Perplexity {
            model,
            file,
            context,
            chunks,
        } => {
            let LoadedModel {
                mut engine,
                tokenizer,
                ..
            } = load_engine_and_tokenizer(&model)?;
            let raw = fs::read_to_string(&file)?;
            let all_tokens = parse_input_tokens(
                &raw,
                tokenizer.as_deref(),
                engine.forward_engine().config.vocab_size,
            )?;
            let ctx = context.max(2);
            let token_chunks: Vec<Vec<TokenId>> = all_tokens
                .chunks(ctx)
                .take(chunks.max(1))
                .filter(|c| c.len() >= 2)
                .map(|c| c.to_vec())
                .collect();
            let ppl = engine.eval_perplexity(&token_chunks)?;
            println!(
                "Perplexity ({} chunks, ctx={}): {:.6}",
                token_chunks.len(),
                ctx,
                ppl
            );
        }
        Commands::Serve {
            port,
            model,
            tls_cert,
            tls_key,
            api_key,
            rate_limit_rpm,
        } => {
            let mut cfg = ServerConfig::new(port);
            cfg.model_path = model.map(PathBuf::from);
            cfg.tls_cert = tls_cert.map(PathBuf::from);
            cfg.tls_key = tls_key.map(PathBuf::from);
            cfg.api_keys = api_key;
            cfg.rate_limit_rpm = rate_limit_rpm;
            println!(
                "Starting Air.rs server on port {port} (tls={})...",
                cfg.tls_cert.is_some()
            );
            start_server_with_config(cfg).await?;
        }
        Commands::Bench { model, iterations } => {
            run_benchmark(model.as_deref(), iterations)?;
        }
        Commands::Tune { model, tokens } => {
            println!("=== Air.rs Tuning (6 real measurements) ===");
            let report = tui::tune::run_tuning_sweep(
                model.as_deref(),
                tokens,
                None,
                |idx, total, label, eta| {
                    let eta_s = eta.map(|s| format!(" (~{s:.1}s left)")).unwrap_or_default();
                    println!("[{idx}/{total}] {label}{eta_s}");
                },
            )?;
            if let Some(r) = report {
                for m in &r.measurements {
                    let star = if m.label == r.winner.label {
                        "★ "
                    } else {
                        "  "
                    };
                    println!(
                        "{star}{:<28} {:>8.1} tok/s ({:+.1}%)",
                        m.label, m.tok_per_sec, m.delta_vs_baseline_pct
                    );
                }
                println!("Saved winner -> {}", r.saved_path);
            }
        }
        Commands::Plan {
            model,
            ctx,
            bpw,
            vision_mb,
            ngram_mb,
            mtp_mb,
            json,
        } => {
            let sys = system::collect_system_snapshot();
            let hw = air_engine::placement::HardwareBudget {
                gpu_name: sys.device_name,
                vram_bytes: sys.total_mem_bytes,
                vram_usable_ratio: 0.88,
                ram_bytes: 23 * 1024 * 1024 * 1024,
                cpu_threads: std::thread::available_parallelism().map_or(8, |n| n.get()),
                pcie_h2d_gbps: 12.5,
                cpu_ram_gbps: 38.0,
            };
            let (model_name, cfg, _est_bpw, auto_vision_bytes, auto_mtp_bytes) =
                air_engine::pipeline::ExecutionEngine::inspect_model_placement_inputs(&model)?;
            let mut plan = air_engine::placement::plan_placement(
                model_name,
                &cfg,
                &hw,
                ctx,
                bpw,
                if vision_mb > 0 {
                    vision_mb * 1024 * 1024
                } else {
                    auto_vision_bytes
                },
                ngram_mb * 1024 * 1024,
                if mtp_mb > 0 {
                    mtp_mb * 1024 * 1024
                } else {
                    auto_mtp_bytes
                },
            );
            plan.data_source =
                "REAL MODEL DIMS + ANALYTICAL ZIPF (skew=1.1; not live expert traces)".to_string();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&plan)
                        .map_err(|e| AirError::Other(e.to_string()))?
                );
            } else {
                print!("{}", air_engine::placement::format_placement_table(&plan));
            }
        }
        Commands::System => {
            profile_system();
        }
        Commands::Pull { model } => {
            println!("Pulling model '{model}' from HuggingFace Hub...");
            let spec = model.clone();
            let path = tokio::task::spawn_blocking(move || ModelHub::new()?.resolve_model(&spec))
                .await
                .map_err(|e| AirError::Hub(format!("pull task failed: {e}")))??;
            println!("Model cached at: {}", path.display());
        }
        Commands::Quantize {
            input,
            output,
            format,
        } => {
            run_quantize_cmd(&input, &output, &format)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_cli_parses_all_subcommands_and_flags() {
        let cli = Cli::try_parse_from([
            "air-rs",
            "run",
            "tests/fixtures/llama",
            "--prompt",
            "hi",
            "--system",
            "sys",
            "--temperature",
            "0.0",
            "--backend",
            "cpu",
            "--speculative",
            "eagle",
        ])
        .unwrap();
        assert!(matches!(cli.command, Some(Commands::Run { .. })));

        let serve = Cli::try_parse_from([
            "air-rs",
            "serve",
            "--port",
            "8443",
            "--tls-cert",
            "cert.pem",
            "--tls-key",
            "key.pem",
        ])
        .unwrap();
        assert!(matches!(
            serve.command,
            Some(Commands::Serve { port: 8443, .. })
        ));
    }

    #[test]
    fn test_embed_perplexity_and_quantize_fixtures() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut bert =
            load_engine_and_tokenizer(root.join("tests/fixtures/bert").to_str().unwrap()).unwrap();
        assert_eq!(bert.chat_model_type, "bert");
        let emb = bert
            .engine
            .embed(&[1, 2, 3, 4], PoolingKind::Mean, true)
            .unwrap();
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);

        let mut llama =
            load_engine_and_tokenizer(root.join("tests/fixtures/llama").to_str().unwrap()).unwrap();
        assert_eq!(llama.chat_model_type, "llama");
        let ppl = llama
            .engine
            .eval_perplexity(&[vec![1, 2, 3, 4, 5]])
            .unwrap();
        assert!(ppl.is_finite() && ppl > 1.0);

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let out_file = std::env::temp_dir().join(format!("air_cli_q4_{ts}.bin"));
        let uqe_file = out_file.with_extension("uqe.json");
        run_quantize_cmd(
            root.join("tests/fixtures/llama").to_str().unwrap(),
            out_file.to_str().unwrap(),
            "Q4_0",
        )
        .unwrap();
        assert!(out_file.exists());
        assert!(uqe_file.exists());

        let mut quant = load_engine_and_tokenizer(uqe_file.to_str().unwrap()).unwrap();
        assert_eq!(quant.chat_model_type, "llama");
        let q_ppl = quant
            .engine
            .eval_perplexity(&[vec![1, 2, 3, 4, 5]])
            .unwrap();
        assert!(q_ppl.is_finite() && q_ppl > 1.0);

        let _ = fs::remove_file(&out_file);
        let _ = fs::remove_file(&uqe_file);

        // PTQ1_0 (1.75 bpw sub-bit) quantize & roundtrip reload
        let ptq_out = std::env::temp_dir().join(format!("air_cli_ptq1_{ts}.bin"));
        let ptq_uqe = ptq_out.with_extension("uqe.json");
        run_quantize_cmd(
            root.join("tests/fixtures/llama").to_str().unwrap(),
            ptq_out.to_str().unwrap(),
            "PTQ1_0",
        )
        .unwrap();
        let mut ptq_loaded = load_engine_and_tokenizer(ptq_uqe.to_str().unwrap()).unwrap();
        let ptq_ppl = ptq_loaded
            .engine
            .eval_perplexity(&[vec![1, 2, 3, 4, 5]])
            .unwrap();
        assert!(ptq_ppl.is_finite() && ptq_ppl > 1.0);
        let _ = fs::remove_file(&ptq_out);
        let _ = fs::remove_file(&ptq_uqe);
    }

    #[test]
    fn test_multimodal_ppm_and_wav_decoding() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let ppm_path = std::env::temp_dir().join(format!("air_mm_{ts}.ppm"));
        let mut ppm = b"P6 4 4 255\n".to_vec();
        ppm.extend(vec![200u8; 4 * 4 * 3]);
        fs::write(&ppm_path, ppm).unwrap();

        let wav_path = std::env::temp_dir().join(format!("air_mm_{ts}.wav"));
        let pcm_samples = 480usize;
        let data_bytes = (pcm_samples * 2) as u32;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&(16_000u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..pcm_samples {
            let s = ((i as f32 * 0.1).sin() * 12000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(&wav_path, wav).unwrap();

        let toks = ingest_multimodal(
            Some(ppm_path.to_str().unwrap()),
            Some(wav_path.to_str().unwrap()),
            None,
        )
        .unwrap();
        assert_eq!(toks.len(), 8);
        let _ = fs::remove_file(&ppm_path);
        let _ = fs::remove_file(&wav_path);
    }
}
