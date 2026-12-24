use air_core::arch::primitives::{resolve_model_type, unwrap_text_config};
use air_core::model::{GgufFile, GgufValue};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramFit {
    Fits,
    Tight,
    Offload,
}

impl VramFit {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Fits => "✓ Fits",
            Self::Tight => "! Tight",
            Self::Offload => "× Offload",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub arch: String,
    pub format_label: String,
    pub bpw: f32,
    pub size_bytes: u64,
    pub tensor_count: usize,
    pub context_length: Option<usize>,
    pub has_tokenizer: bool,
    pub has_mtp: bool,
    pub hadamard: bool,
    pub is_fixture: bool,
    pub fit: VramFit,
}

pub fn compute_vram_fit(model_bytes: u64, device_mem_bytes: u64) -> VramFit {
    if device_mem_bytes == 0 {
        return VramFit::Tight;
    }
    let ratio = model_bytes as f64 / device_mem_bytes as f64;
    if ratio <= 0.65 {
        VramFit::Fits
    } else if ratio <= 0.90 {
        VramFit::Tight
    } else {
        VramFit::Offload
    }
}

pub fn estimate_quant_bytes(src_bytes: u64, src_bpw: f32, target_bpw: f32) -> u64 {
    if src_bytes == 0 || src_bpw <= 0.0 || target_bpw <= 0.0 {
        return 0;
    }
    ((src_bytes as f64) * (target_bpw as f64 / src_bpw as f64)).ceil() as u64
}

pub use air_core::format_bytes;

pub fn default_scan_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(h) = air_core::home_dir() {
        roots.push(h.join(".air-rs").join("hub"));
        roots.push(h.join(".cache").join("huggingface").join("hub"));
        roots.push(h.join(".lmstudio").join("models"));
    }
    roots.push(PathBuf::from("models"));
    roots.push(PathBuf::from("tests/fixtures"));
    roots
}

pub fn scan_models(extra_roots: &[PathBuf], device_mem_bytes: u64) -> Vec<ModelEntry> {
    let mut roots = default_scan_roots();
    for r in extra_roots {
        if !roots.contains(r) {
            roots.push(r.clone());
        }
    }
    let mut out = Vec::new();
    for root in roots {
        if !root.exists() {
            continue;
        }
        scan_recursive(&root, 0, 3, device_mem_bytes, &mut out);
    }
    out.sort_by(|a, b| {
        a.is_fixture
            .cmp(&b.is_fixture)
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

fn scan_recursive(
    path: &Path,
    depth: usize,
    max_depth: usize,
    device_mem_bytes: u64,
    out: &mut Vec<ModelEntry>,
) {
    if let Some(entry) = inspect_model_path(path, device_mem_bytes) {
        if !out.iter().any(|m: &ModelEntry| m.path == entry.path) {
            out.push(entry);
        }
        return;
    }
    if depth >= max_depth || !path.is_dir() {
        return;
    }
    let Ok(read) = fs::read_dir(path) else {
        return;
    };
    for item in read.flatten() {
        scan_recursive(&item.path(), depth + 1, max_depth, device_mem_bytes, out);
    }
}

fn is_fixture_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    s.contains("tests/fixtures") || s.contains("tests\\fixtures")
}

/// Reads only SafeTensors JSON headers (never tensor payloads) to count tensors and infer dominant bpw.
fn safetensors_header_stats(dir: &Path) -> (usize, f32) {
    let Ok(rd) = fs::read_dir(dir) else {
        return (0, 16.0);
    };
    let mut total_tensors = 0usize;
    let mut bpw_counts: [usize; 4] = [0, 0, 0, 0]; // [32, 16, 8, 4]
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file()
            || !p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.ends_with(".safetensors"))
        {
            continue;
        }
        let Ok(mut f) = File::open(&p) else {
            continue;
        };
        let mut len_buf = [0u8; 8];
        if f.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            continue;
        }
        let mut hdr = vec![0u8; header_len as usize];
        if f.read_exact(&mut hdr).is_err() {
            continue;
        }
        let Ok(val) = serde_json::from_slice::<serde_json::Value>(&hdr) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            total_tensors += 1;
            match v.get("dtype").and_then(|d| d.as_str()).unwrap_or("") {
                "F32" | "I32" => bpw_counts[0] += 1,
                "F16" | "BF16" | "I16" => bpw_counts[1] += 1,
                "F8_E4M3" | "F8_E5M2" | "I8" | "U8" => bpw_counts[2] += 1,
                "I4" | "U4" => bpw_counts[3] += 1,
                _ => {}
            }
        }
    }
    let dominant_idx = bpw_counts
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| *c)
        .filter(|(_, c)| **c > 0)
        .map(|(i, _)| i)
        .unwrap_or(1);
    let bpw = [32.0, 16.0, 8.0, 4.0][dominant_idx];
    (total_tensors, bpw)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

pub fn inspect_model_path(path: &Path, device_mem_bytes: u64) -> Option<ModelEntry> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();

    if path.is_dir() && path.join("config.json").is_file() {
        let cfg_raw = fs::read_to_string(path.join("config.json")).ok()?;
        let val: serde_json::Value = serde_json::from_str(&cfg_raw).ok()?;
        let root = val.as_object()?;
        let (text, outer) = unwrap_text_config(root);
        let arch = resolve_model_type(text, outer);
        let context_length = text
            .get("max_position_embeddings")
            .or_else(|| outer.get("max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let has_mtp = text
            .get("num_nextn_predict_layers")
            .and_then(|v| v.as_u64())
            .is_some_and(|n| n > 0);
        let hadamard = text
            .get("hadamard")
            .or_else(|| outer.get("hadamard"))
            .is_some();
        let has_tokenizer = path.join("tokenizer.json").is_file()
            || path.join("tiktoken.model").is_file()
            || path.join("vocab.json").is_file()
            || path.join("tokenizer.model").is_file()
            || path.join("vocab.txt").is_file();
        let size_bytes = dir_size_bytes(path);
        let has_uqe = fs::read_dir(path).ok().is_some_and(|rd| {
            rd.flatten().any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|s| s.ends_with(".uqe.json"))
            })
        });
        let (st_tensors, st_bpw) = safetensors_header_stats(path);
        let (format_label, bpw) = if has_uqe {
            ("UQE".to_string(), 4.5)
        } else {
            ("SafeTensors".to_string(), st_bpw)
        };
        let fit = compute_vram_fit(size_bytes, device_mem_bytes);
        return Some(ModelEntry {
            name,
            path: path.to_path_buf(),
            arch,
            format_label,
            bpw,
            size_bytes,
            tensor_count: st_tensors,
            context_length,
            has_tokenizer,
            has_mtp,
            hadamard,
            is_fixture: is_fixture_path(path),
            fit,
        });
    }

    if path.is_file() {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let size_bytes = fs::metadata(path).ok()?.len();
        if fname.to_ascii_lowercase().ends_with(".gguf") {
            let (arch, tensor_count, has_tokenizer, context_length, hadamard) =
                match GgufFile::open(path) {
                    Ok(g) => {
                        let arch = match g.metadata.get("general.architecture") {
                            Some(GgufValue::String(s)) => s.clone(),
                            _ => "llama".to_string(),
                        };
                        let ctx = g
                            .metadata
                            .get(&format!("{arch}.context_length"))
                            .and_then(|v| match v {
                                GgufValue::Uint32(n) => Some(*n as usize),
                                GgufValue::Uint64(n) => Some(*n as usize),
                                _ => None,
                            });
                        let has_tok = g.metadata.contains_key("tokenizer.ggml.tokens");
                        let had = g.metadata.contains_key("bonsai")
                            || arch.to_ascii_lowercase().contains("bonsai");
                        (arch, g.tensor_count as usize, has_tok, ctx, had)
                    }
                    Err(_) => ("gguf".to_string(), 0, false, None, false),
                };
            return Some(ModelEntry {
                name,
                path: path.to_path_buf(),
                arch,
                format_label: "GGUF".to_string(),
                bpw: 4.5,
                size_bytes,
                tensor_count,
                context_length,
                has_tokenizer,
                has_mtp: false,
                hadamard,
                is_fixture: is_fixture_path(path),
                fit: compute_vram_fit(size_bytes, device_mem_bytes),
            });
        }
        if fname.ends_with(".uqe.json") {
            let raw = fs::read_to_string(path).ok()?;
            let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
            let fmt = v
                .get("format")
                .and_then(|x| x.as_str())
                .unwrap_or("UQE")
                .to_string();
            let tc = v.get("tensor_count").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let bin_bytes = v
                .get("total_bytes")
                .and_then(|x| x.as_u64())
                .unwrap_or(size_bytes);
            let arch = v
                .get("config")
                .and_then(|c| c.as_object())
                .map(|r| {
                    let (t, o) = unwrap_text_config(r);
                    resolve_model_type(t, o)
                })
                .unwrap_or_else(|| "uqe".to_string());
            let bpw = match fmt.to_ascii_uppercase().as_str() {
                "PTQ1_0" => 1.75,
                "Q1_0_G128" | "Q1_0" => 1.125,
                "Q8_0" => 8.5,
                _ => 4.5,
            };
            let has_tok = path.parent().is_some_and(|p| {
                p.join("tokenizer.json").is_file() || p.join("tiktoken.model").is_file()
            });
            return Some(ModelEntry {
                name,
                path: path.to_path_buf(),
                arch,
                format_label: fmt,
                bpw,
                size_bytes: bin_bytes,
                tensor_count: tc,
                context_length: None,
                has_tokenizer: has_tok,
                has_mtp: false,
                hadamard: false,
                is_fixture: is_fixture_path(path),
                fit: compute_vram_fit(bin_bytes, device_mem_bytes),
            });
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_header_stats_and_fixture_flag() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/bert");
        let entry = inspect_model_path(&dir, 12 * 1024 * 1024 * 1024).unwrap();
        assert!(entry.is_fixture);
        assert!(
            entry.tensor_count > 0,
            "expected real tensor count from header"
        );
        assert!(
            entry.bpw >= 16.0,
            "expected F32/F16 bpw from header, got {}",
            entry.bpw
        );
    }
}
