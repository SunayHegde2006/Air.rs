use crate::error::{AirError, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Resolves a HuggingFace API token using standard precedence (never logs the token value):
/// 1. Explicit override (e.g. from TUI session)
/// 2. `HF_TOKEN` env var
/// 3. `HUGGING_FACE_HUB_TOKEN` env var
/// 4. `~/.cache/huggingface/token` (`huggingface-cli login`)
/// 5. `~/.air-rs/hf_token` (saved via `[9] Download` -> `[t]`)
pub fn resolve_hf_token(explicit: Option<&str>) -> Option<String> {
    if let Some(t) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(t.to_string());
    }
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = std::env::var(var) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    if let Some(base) = crate::home_dir() {
        for rel in [".cache/huggingface/token", ".air-rs/hf_token"] {
            if let Ok(raw) = std::fs::read_to_string(base.join(rel)) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

/// Saves a HuggingFace token to `~/.air-rs/hf_token` (`0600` on Unix).
pub fn save_hf_token(token: &str) -> Result<PathBuf> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(AirError::Hub("Token cannot be empty".into()));
    }
    let home = crate::home_dir()
        .ok_or_else(|| AirError::Hub("Could not find user home directory".into()))?;
    let dir = home.join(".air-rs");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("hf_token");
    std::fs::write(&path, trimmed)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

/// Masks a HuggingFace token for UI display (`hf_••••abcd`).
pub fn mask_hf_token(token: &str) -> String {
    let t = token.trim();
    if t.len() <= 7 {
        return "••••".to_string();
    }
    let prefix: String = t.chars().take(3).collect();
    let suffix: String = t
        .chars()
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{prefix}••••{suffix}")
}

fn send_hf_get_with_retry(
    url: &str,
    token: Option<&str>,
    range_start: Option<u64>,
    cancel: Option<&AtomicBool>,
) -> Result<reqwest::blocking::Response> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("air-rs/2.1.0")
        .build()
        .map_err(|e| AirError::Hub(format!("HTTP client init failed: {e}")))?;
    let max_attempts = 4usize;
    for attempt in 0..max_attempts {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(AirError::Hub("Download cancelled".into()));
        }
        let mut req = client.get(url);
        if let Some(tok) = token {
            req = req.bearer_auth(tok);
        }
        if let Some(off) = range_start.filter(|&n| n > 0) {
            req = req.header(reqwest::header::RANGE, format!("bytes={off}-"));
        }
        let resp = req
            .send()
            .map_err(|e| AirError::Hub(format!("HTTP request failed: {e}")))?;
        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS
            || status == reqwest::StatusCode::SERVICE_UNAVAILABLE
        {
            if attempt + 1 < max_attempts {
                let wait_secs = resp
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(1u64 << attempt)
                    .min(30);
                for _ in 0..(wait_secs * 10) {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(AirError::Hub("Download cancelled".into()));
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                continue;
            }
            return Err(AirError::Hub(
                "HuggingFace rate-limited (HTTP 429). Set HF_TOKEN or press [t] in [9] Download to authenticate for faster downloads.".into(),
            ));
        }
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(AirError::Hub(format!(
                "HTTP {status}: gated or restricted model — set HF_TOKEN or press [t] in [9] Download to sign in."
            )));
        }
        return Ok(resp);
    }
    Err(AirError::Hub("Exhausted HTTP retries".into()))
}

pub struct ModelHub {
    cache_dir: PathBuf,
}

fn sanitize_cache_key(spec: &str) -> String {
    spec.chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '?' | '&' | '=' => '_',
            _ => c,
        })
        .collect()
}

impl ModelHub {
    pub fn new() -> Result<Self> {
        let home = crate::home_dir()
            .ok_or_else(|| AirError::Hub("Could not find user home directory".to_string()))?;
        Self::with_cache_dir(home.join(".air-rs").join("hub"))
    }

    pub fn with_cache_dir(cache_dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&cache_dir)?;
        Ok(Self { cache_dir })
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn cache_path_for(&self, model_spec: &str) -> PathBuf {
        self.cache_dir.join(sanitize_cache_key(model_spec))
    }

    /// Searches HuggingFace Hub models filtered to GGUF repositories (authenticated if token set).
    pub fn search_hf_models(&self, query: &str, limit: usize) -> Result<Vec<HfRepoSummary>> {
        self.search_hf_models_with_token(query, limit, None)
    }

    pub fn search_hf_models_with_token(
        &self,
        query: &str,
        limit: usize,
        explicit_token: Option<&str>,
    ) -> Result<Vec<HfRepoSummary>> {
        let q = query.trim().replace(' ', "+");
        let url = format!(
            "https://huggingface.co/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={}",
            limit.clamp(1, 50)
        );
        let tok = resolve_hf_token(explicit_token);
        let body = send_hf_get_with_retry(&url, tok.as_deref(), None, None)?
            .error_for_status()
            .map_err(|e| AirError::Hub(format!("HF search HTTP error: {e}")))?
            .text()
            .map_err(|e| AirError::Hub(format!("HF search read failed: {e}")))?;
        parse_hf_search_json(&body)
    }

    /// Fetches file listing (`rfilename` + exact byte size via `blobs=true`) for one HF repo.
    pub fn fetch_hf_repo_bundle(&self, repo_id: &str) -> Result<HfModelBundle> {
        self.fetch_hf_repo_bundle_with_token(repo_id, None)
    }

    pub fn fetch_hf_repo_bundle_with_token(
        &self,
        repo_id: &str,
        explicit_token: Option<&str>,
    ) -> Result<HfModelBundle> {
        let url = format!("https://huggingface.co/api/models/{repo_id}?blobs=true");
        let tok = resolve_hf_token(explicit_token);
        let body = send_hf_get_with_retry(&url, tok.as_deref(), None, None)?
            .error_for_status()
            .map_err(|e| AirError::Hub(format!("HF repo HTTP error: {e}")))?
            .text()
            .map_err(|e| AirError::Hub(format!("HF repo read failed: {e}")))?;
        let files = parse_hf_repo_files_json(&body)?;
        Ok(classify_repo_files(repo_id, &files))
    }

    /// Downloads a selected model quantization + optional vision `mmproj` + optional MTP files
    /// into `~/.air-rs/hub/<provider>--<repo>/` atomically with byte progress and cancel support.
    pub fn download_bundle_with_progress<F>(
        &self,
        repo_id: &str,
        files: &[String],
        cancel: Option<&AtomicBool>,
        mut on_progress: F,
    ) -> Result<PathBuf>
    where
        F: FnMut(&str, usize, usize, u64, Option<u64>),
    {
        if files.is_empty() {
            return Err(AirError::Hub("No files selected for download".into()));
        }
        let repo_dir = self.cache_dir.join(sanitize_cache_key(repo_id));
        std::fs::create_dir_all(&repo_dir)?;
        let total_files = files.len();
        for (idx, rel) in files.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(AirError::Hub("Download cancelled".into()));
            }
            let local_name = Path::new(rel)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(rel);
            let dest = repo_dir.join(local_name);
            if dest.exists() {
                let sz = dest.metadata().map(|m| m.len()).ok();
                on_progress(local_name, idx + 1, total_files, sz.unwrap_or(0), sz);
                continue;
            }
            let url = format!("https://huggingface.co/{repo_id}/resolve/main/{rel}");
            self.download_file_with_progress(&url, &dest, cancel, &mut |done, tot| {
                on_progress(local_name, idx + 1, total_files, done, tot);
            })?;
        }
        Ok(repo_dir)
    }

    pub fn resolve_model(&self, model_spec: &str) -> Result<PathBuf> {
        self.resolve_model_with_progress(model_spec, None, |_, _| {})
    }

    pub fn resolve_model_with_progress<F>(
        &self,
        model_spec: &str,
        cancel: Option<&AtomicBool>,
        mut on_progress: F,
    ) -> Result<PathBuf>
    where
        F: FnMut(u64, Option<u64>),
    {
        let path = Path::new(model_spec);
        if path.exists() {
            return Ok(path.to_path_buf());
        }

        // Canonical cache lookup shared across URL and HuggingFace shorthands.
        let cached_file = self.cache_path_for(model_spec);
        if cached_file.exists() {
            return Ok(cached_file);
        }

        // Backward-compatible legacy cache key (`/` -> `--`) if already populated.
        let legacy_file = self.cache_dir.join(model_spec.replace('/', "--"));
        if legacy_file.exists() {
            return Ok(legacy_file);
        }

        if model_spec.starts_with("http://") || model_spec.starts_with("https://") {
            self.download_file_with_progress(model_spec, &cached_file, cancel, &mut on_progress)?;
            return Ok(cached_file);
        }

        // HuggingFace Hub shorthand: `<org>/<repo>/<filename>` or `<org>/<repo>` (probes config/model)
        let parts: Vec<&str> = model_spec.split('/').filter(|s| !s.is_empty()).collect();
        if parts.len() >= 2 {
            let repo = format!("{}/{}", parts[0], parts[1]);
            let candidates: Vec<String> = if parts.len() >= 3 {
                vec![parts[2..].join("/")]
            } else {
                vec!["model.safetensors".to_string(), "config.json".to_string()]
            };
            let mut last_err = None;
            for file in candidates {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(AirError::Hub("Download cancelled".into()));
                }
                let hf_url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
                match self.download_file_with_progress(
                    &hf_url,
                    &cached_file,
                    cancel,
                    &mut on_progress,
                ) {
                    Ok(()) => return Ok(cached_file),
                    Err(e) => last_err = Some(e),
                }
            }
            if let Some(err) = last_err {
                return Err(err);
            }
        }

        Err(AirError::Hub(format!(
            "Model '{model_spec}' not found locally or in cache"
        )))
    }

    pub fn download_file_with_progress<F>(
        &self,
        url: &str,
        target_path: &Path,
        cancel: Option<&AtomicBool>,
        on_progress: &mut F,
    ) -> Result<()>
    where
        F: FnMut(u64, Option<u64>),
    {
        if let Some(parent) = target_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(
            "{}.download.tmp",
            target_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
        );
        let tmp_path = target_path.with_file_name(tmp_name);
        // Preserve partial `.download.tmp` so interrupted/429 multi-GB HF downloads resume cleanly via HTTP Range!
        let existing_bytes = tmp_path.metadata().map(|m| m.len()).unwrap_or(0);
        let tok = if url.contains("huggingface.co") {
            resolve_hf_token(None)
        } else {
            None
        };
        let mut response = send_hf_get_with_retry(
            url,
            tok.as_deref(),
            (existing_bytes > 0).then_some(existing_bytes),
            cancel,
        )?;
        let status = response.status();
        let resuming = status == reqwest::StatusCode::PARTIAL_CONTENT && existing_bytes > 0;
        if !status.is_success() {
            if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing_bytes > 0 {
                // Already completely downloaded in `.download.tmp`
                std::fs::rename(&tmp_path, target_path)?;
                return Ok(());
            }
            return Err(AirError::Hub(format!(
                "HTTP error downloading model: {status}"
            )));
        }

        let total =
            response
                .content_length()
                .map(|rem| if resuming { rem + existing_bytes } else { rem });
        let mut downloaded = if resuming { existing_bytes } else { 0 };
        let mut buf = [0u8; 64 * 1024];
        let mut file = if resuming {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&tmp_path)?
        } else {
            std::fs::File::create(&tmp_path)?
        };
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                // Keep `.download.tmp` so the next download resumes where it stopped!
                return Err(AirError::Hub(
                    "Download paused (partial file kept for Range resume)".into(),
                ));
            }
            let n = std::io::Read::read(&mut response, &mut buf)
                .map_err(|e| AirError::Hub(format!("Failed to read bytes: {e}")))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            downloaded += n as u64;
            on_progress(downloaded, total);
        }
        drop(file);
        std::fs::rename(&tmp_path, target_path)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct HfRepoSummary {
    pub repo_id: String,
    pub provider: String,
    pub model_name: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Debug, Clone)]
pub struct HfFileEntry {
    pub rfilename: String,
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct HfModelBundle {
    pub repo_id: String,
    pub provider: String,
    pub model_name: String,
    /// Quantized GGUF weights (excludes `mmproj` and `mtp` sidecars).
    pub quant_files: Vec<HfFileEntry>,
    /// Optional multimodal projector files (`mmproj-BF16.gguf`, `mmproj-Q8_0.gguf`, etc.).
    pub mmproj_files: Vec<HfFileEntry>,
    /// Optional MTP / speculative draft sidecar files.
    pub mtp_files: Vec<HfFileEntry>,
    /// Support metadata files (`config.json`, `tokenizer.json`, etc.).
    pub support_files: Vec<HfFileEntry>,
}

impl HfModelBundle {
    pub fn has_vision(&self) -> bool {
        !self.mmproj_files.is_empty()
    }

    pub fn has_mtp(&self) -> bool {
        !self.mtp_files.is_empty()
    }
}

pub fn split_hf_repo_id(repo_id: &str) -> (String, String) {
    let mut parts = repo_id.splitn(2, '/');
    let provider = parts.next().unwrap_or("community").to_string();
    let model = parts.next().unwrap_or(repo_id).to_string();
    (provider, model)
}

pub fn parse_hf_search_json(body: &str) -> Result<Vec<HfRepoSummary>> {
    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| AirError::Hub(format!("Invalid HF search JSON: {e}")))?;
    let arr = val
        .as_array()
        .ok_or_else(|| AirError::Hub("Expected JSON array from HF search".into()))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let (provider, model_name) = split_hf_repo_id(id);
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        out.push(HfRepoSummary {
            repo_id: id.to_string(),
            provider,
            model_name,
            downloads,
            likes,
        });
    }
    Ok(out)
}

pub fn parse_hf_repo_files_json(body: &str) -> Result<Vec<HfFileEntry>> {
    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| AirError::Hub(format!("Invalid HF repo JSON: {e}")))?;
    let Some(siblings) = val.get("siblings").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(siblings.len());
    for s in siblings {
        let Some(rf) = s.get("rfilename").and_then(|v| v.as_str()) else {
            continue;
        };
        let size_bytes = s.get("size").and_then(|v| v.as_u64()).or_else(|| {
            s.get("lfs")
                .and_then(|l| l.get("size"))
                .and_then(|v| v.as_u64())
        });
        out.push(HfFileEntry {
            rfilename: rf.to_string(),
            size_bytes,
        });
    }
    Ok(out)
}

/// Automatically separates a repo's files into main quant GGUFs, vision `mmproj`, MTP sidecars, and metadata.
pub fn classify_repo_files(repo_id: &str, files: &[HfFileEntry]) -> HfModelBundle {
    let (provider, model_name) = split_hf_repo_id(repo_id);
    let mut quant_files = Vec::new();
    let mut mmproj_files = Vec::new();
    let mut mtp_files = Vec::new();
    let mut support_files = Vec::new();

    for f in files {
        let low = f.rfilename.to_ascii_lowercase();
        if low.ends_with(".gguf") {
            if low.contains("mmproj") {
                mmproj_files.push(f.clone());
            } else if low.contains("mtp")
                || low.contains("nextn")
                || low.contains("draft")
                || low.contains("dflash")
                || low.contains("eagle")
            {
                mtp_files.push(f.clone());
            } else {
                quant_files.push(f.clone());
            }
        } else if low == "config.json" || low == "tokenizer.json" || low == "hadamard.json" {
            support_files.push(f.clone());
        } else if (low.contains("mtp") || low.contains("dflash") || low.contains("eagle"))
            && low.ends_with(".safetensors")
        {
            mtp_files.push(f.clone());
        }
    }

    HfModelBundle {
        repo_id: repo_id.to_string(),
        provider,
        model_name,
        quant_files,
        mmproj_files,
        mtp_files,
        support_files,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hf_search_and_bundle_classification() {
        let search = r#"[
          {"id":"unsloth/Qwen4-35B-A3B-GGUF","downloads":9999,"likes":420},
          {"id":"bartowski/Qwen4-35B-A3B-GGUF","downloads":5000,"likes":210}
        ]"#;
        let hits = parse_hf_search_json(search).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].provider, "unsloth");
        assert_eq!(hits[0].model_name, "Qwen4-35B-A3B-GGUF");

        let repo = r#"{
          "siblings": [
            {"rfilename": "Qwen4-35B-A3B-UD-IQ4_XS.gguf", "size": 19000000000},
            {"rfilename": "Qwen4-35B-A3B-Q8_0.gguf", "lfs": {"size": 37000000000}},
            {"rfilename": "mmproj-BF16.gguf", "size": 902822144},
            {"rfilename": "mmproj-F16.gguf", "size": 899283200},
            {"rfilename": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "size": 2006805984},
            {"rfilename": "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "size": 240357440},
            {"rfilename": "config.json", "size": 2048}
          ]
        }"#;
        let files = parse_hf_repo_files_json(repo).unwrap();
        let b = classify_repo_files("unsloth/Qwen4-35B-A3B-GGUF", &files);
        assert!(b.has_vision());
        assert!(b.has_mtp());
        assert_eq!(b.quant_files.len(), 2);
        assert_eq!(b.mmproj_files.len(), 2);
        assert_eq!(b.mtp_files.len(), 2);
        assert_eq!(b.support_files.len(), 1);
        assert_eq!(b.mmproj_files[0].rfilename, "mmproj-BF16.gguf");
        assert_eq!(b.mmproj_files[0].size_bytes, Some(902_822_144));
        assert_eq!(b.quant_files[1].size_bytes, Some(37_000_000_000));
    }

    #[test]
    fn test_hf_token_masking_and_resolution() {
        assert_eq!(mask_hf_token("hf_1234567890abcd"), "hf_••••abcd");
        assert_eq!(mask_hf_token("short"), "••••");
        assert_eq!(
            resolve_hf_token(Some("hf_custom_tok")).as_deref(),
            Some("hf_custom_tok")
        );
    }

    #[test]
    fn test_hub_url_cache_key_consistency() {
        let dir = std::env::temp_dir().join(format!(
            "air_hub_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let hub = ModelHub::with_cache_dir(dir.clone()).unwrap();
        let url = "https://example.com/org/repo/resolve/main/model.gguf";
        let cached = hub.cache_path_for(url);
        std::fs::write(&cached, b"GGUF").unwrap();
        let resolved = hub.resolve_model(url).unwrap();
        assert_eq!(resolved, cached);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
