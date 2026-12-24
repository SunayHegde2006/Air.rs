#![allow(clippy::not_unsafe_ptr_arg_deref)]

use air_core::model::GgufFile;
use air_core::ops::forward::PoolingKind;
use air_core::tokenizer::{load_hf_tokenizer, Tokenizer};
use air_core::types::TokenId;
use air_engine::pipeline::ExecutionEngine;
use air_engine::sampler::SamplingParams;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;

pub struct AirEngineHandle {
    pub engine: ExecutionEngine,
    pub tokenizer: Option<Box<dyn Tokenizer>>,
    pub max_tokens: usize,
    pub temperature: f32,
}

#[derive(serde::Deserialize, Default)]
struct InitConfig {
    vocab_size: Option<usize>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
}

#[no_mangle]
pub extern "C" fn air_engine_init(
    model_path: *const c_char,
    config_json: *const c_char,
) -> *mut AirEngineHandle {
    if model_path.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = unsafe { CStr::from_ptr(model_path) }.to_string_lossy();
    let cfg: InitConfig = if config_json.is_null() {
        InitConfig::default()
    } else {
        let raw = unsafe { CStr::from_ptr(config_json) }.to_string_lossy();
        serde_json::from_str(raw.as_ref()).unwrap_or_default()
    };

    let path = Path::new(path_str.as_ref());
    let (engine, tokenizer) = if path.is_dir() {
        match ExecutionEngine::from_model_dir(path) {
            Ok(mut eng) => {
                eng.load_placement_overrides_default();
                (eng, load_hf_tokenizer(path))
            }
            Err(_) => return std::ptr::null_mut(),
        }
    } else if path.is_file()
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".uqe.json"))
    {
        match ExecutionEngine::from_uqe_manifest(path) {
            Ok((eng, _)) => {
                let tok = path
                    .parent()
                    .filter(|d| !d.as_os_str().is_empty())
                    .and_then(load_hf_tokenizer);
                (eng, tok)
            }
            Err(_) => return std::ptr::null_mut(),
        }
    } else if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let tok = GgufFile::open(path)
            .ok()
            .and_then(|g| g.extract_tokenizer());
        match ExecutionEngine::from_gguf_packed(path) {
            Ok(mut eng) => {
                eng.load_placement_overrides_default();
                (eng, tok)
            }
            Err(_) => return std::ptr::null_mut(),
        }
    } else if path_str.as_ref() == "mock.gguf" {
        (
            ExecutionEngine::new(cfg.vocab_size.unwrap_or(256), 256),
            None,
        )
    } else {
        return std::ptr::null_mut();
    };

    Box::into_raw(Box::new(AirEngineHandle {
        engine,
        tokenizer,
        max_tokens: cfg.max_tokens.unwrap_or(16).clamp(1, 512),
        temperature: cfg.temperature.unwrap_or(0.7),
    }))
}

#[no_mangle]
pub extern "C" fn air_engine_free(handle: *mut AirEngineHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[no_mangle]
pub extern "C" fn air_engine_generate(
    handle: *mut AirEngineHandle,
    prompt: *const c_char,
    output_buf: *mut c_char,
    output_buf_len: usize,
) -> i32 {
    if handle.is_null() || prompt.is_null() || output_buf.is_null() || output_buf_len == 0 {
        return -1;
    }

    let prompt_str = unsafe { CStr::from_ptr(prompt) }.to_string_lossy();
    let handle_ref = unsafe { &mut *handle };
    let vocab_size = handle_ref.engine.forward_engine().config.vocab_size.max(1) as u32;

    let mut history: Vec<TokenId> = if let Some(tok) = &handle_ref.tokenizer {
        tok.encode(prompt_str.as_ref(), true)
            .unwrap_or_else(|_| vec![1 % vocab_size])
    } else if prompt_str.is_empty() {
        vec![1 % vocab_size]
    } else {
        prompt_str
            .bytes()
            .take(64)
            .map(|b| (b as u32 + 1) % vocab_size)
            .collect()
    };
    if history.is_empty() {
        history.push(1 % vocab_size);
    }

    let params = SamplingParams {
        temperature: handle_ref.temperature,
        ..Default::default()
    };

    let mut generated_tokens = Vec::with_capacity(handle_ref.max_tokens);
    let eos_id = handle_ref
        .tokenizer
        .as_deref()
        .and_then(|t| t.eos_token_id());
    for _ in 0..handle_ref.max_tokens {
        match handle_ref.engine.step(&mut history, &params) {
            Ok(tok) => {
                generated_tokens.push(tok);
                if eos_id == Some(tok) {
                    break;
                }
            }
            Err(_) => return -4,
        }
    }

    let rendered = if let Some(tok) = &handle_ref.tokenizer {
        tok.decode(&generated_tokens)
            .unwrap_or_else(|_| format!("{generated_tokens:?}"))
    } else {
        generated_tokens
            .iter()
            .map(|t| format!("token_{t}"))
            .collect::<Vec<_>>()
            .join(" ")
    };

    let response = match CString::new(rendered) {
        Ok(s) => s,
        Err(_) => return -3,
    };

    let bytes = response.as_bytes_with_nul();
    if bytes.len() > output_buf_len {
        return -2;
    }

    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, output_buf, bytes.len());
    }

    0
}

#[no_mangle]
pub extern "C" fn air_engine_embed(
    handle: *mut AirEngineHandle,
    tokens: *const u32,
    num_tokens: usize,
    pooling: i32,
    normalize: i32,
    out_buf: *mut f32,
    out_cap: usize,
) -> i32 {
    if handle.is_null() || tokens.is_null() || out_buf.is_null() || num_tokens == 0 {
        return -1;
    }
    let pooling_kind = match pooling {
        0 => PoolingKind::Mean,
        1 => PoolingKind::Cls,
        2 => PoolingKind::Last,
        _ => return -4,
    };
    let handle_ref = unsafe { &mut *handle };
    let token_slice = unsafe { std::slice::from_raw_parts(tokens, num_tokens) };
    let emb = match handle_ref
        .engine
        .embed(token_slice, pooling_kind, normalize != 0)
    {
        Ok(v) => v,
        Err(_) => return -5,
    };
    if emb.len() > out_cap {
        return -2;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(emb.as_ptr(), out_buf, emb.len());
    }
    emb.len() as i32
}

#[no_mangle]
pub extern "C" fn air_server_start(port: u16) -> i32 {
    let rt = match tokio::runtime::Runtime::new() {
        Ok(r) => r,
        Err(_) => return -1,
    };

    rt.block_on(async {
        if air_server::start_server(port).await.is_err() {
            -1
        } else {
            0
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_ffi_generate_and_embed_bert_fixture() {
        let missing = CString::new("/nonexistent/model.gguf").unwrap();
        assert!(air_engine_init(missing.as_ptr(), std::ptr::null()).is_null());

        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/bert");
        let path_c = CString::new(fixture.to_string_lossy().as_ref()).unwrap();
        let cfg_c = CString::new(r#"{"max_tokens":4,"temperature":0.0}"#).unwrap();
        let handle = air_engine_init(path_c.as_ptr(), cfg_c.as_ptr());
        assert!(!handle.is_null());

        let tokens = [1u32, 2, 3, 4];
        let mut emb = [0.0f32; 128];
        let dim = air_engine_embed(
            handle,
            tokens.as_ptr(),
            tokens.len(),
            0,
            1,
            emb.as_mut_ptr(),
            emb.len(),
        );
        assert!(dim > 0);
        let norm: f32 = emb[..dim as usize]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        let prompt = CString::new("hello").unwrap();
        let mut out = [0 as c_char; 512];
        let rc = air_engine_generate(handle, prompt.as_ptr(), out.as_mut_ptr(), out.len());
        assert_eq!(rc, 0);
        let text = unsafe { CStr::from_ptr(out.as_ptr()) }.to_string_lossy();
        assert!(text.contains("token_"), "unexpected output: {text}");

        air_engine_free(handle);
    }
}
