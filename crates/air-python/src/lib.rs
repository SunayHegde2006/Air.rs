use air_core::model::GgufFile;
use air_core::ops::forward::PoolingKind;
use air_core::tokenizer::{load_hf_tokenizer, Tokenizer};
use air_core::types::TokenId;
use air_engine::pipeline::ExecutionEngine;
use air_engine::sampler::SamplingParams;
use air_server::{start_server_with_config, ServerConfig};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyList};
use std::path::{Path, PathBuf};

fn parse_pooling(pooling: &str) -> PyResult<PoolingKind> {
    match pooling.to_ascii_lowercase().as_str() {
        "mean" => Ok(PoolingKind::Mean),
        "cls" => Ok(PoolingKind::Cls),
        "last" => Ok(PoolingKind::Last),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported pooling '{other}', expected mean|cls|last"
        ))),
    }
}

fn load_engine_and_tokenizer(
    model_path: &str,
    vocab_size: usize,
) -> PyResult<(ExecutionEngine, Option<Box<dyn Tokenizer>>)> {
    let p = Path::new(model_path);
    if p.is_dir() {
        let mut eng = ExecutionEngine::from_model_dir(p)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        eng.load_placement_overrides_default();
        let tok = load_hf_tokenizer(p);
        Ok((eng, tok))
    } else if p.is_file()
        && p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".uqe.json"))
    {
        let (eng, _) = ExecutionEngine::from_uqe_manifest(p)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let tok = p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .and_then(load_hf_tokenizer);
        Ok((eng, tok))
    } else if p.is_file()
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let gf = GgufFile::open(p)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let tok = gf.extract_tokenizer();
        let mut eng = ExecutionEngine::from_gguf_packed(p)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        eng.load_placement_overrides_default();
        Ok((eng, tok))
    } else if model_path == "mock.gguf" {
        Ok((ExecutionEngine::new(vocab_size, 1024), None))
    } else {
        Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
            "model path not found or unsupported format: '{model_path}'"
        )))
    }
}

fn text_to_tokens(
    text: &str,
    tokenizer: Option<&dyn Tokenizer>,
    vocab_size: usize,
) -> PyResult<Vec<TokenId>> {
    let v = vocab_size.max(1) as u32;
    if let Some(tok) = tokenizer {
        let mut ids = tok
            .encode(text, true)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        if ids.is_empty() {
            ids.push(1 % v);
        }
        return Ok(ids);
    }
    if text.is_empty() {
        return Ok(vec![1 % v]);
    }
    Ok(text.bytes().take(256).map(|b| (b as u32 + 1) % v).collect())
}

#[pyclass(name = "Engine")]
pub struct PyEngine {
    engine: ExecutionEngine,
    tokenizer: Option<Box<dyn Tokenizer>>,
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (model_path, vocab_size=32000))]
    fn new(model_path: String, vocab_size: usize) -> PyResult<Self> {
        let (engine, tokenizer) = load_engine_and_tokenizer(&model_path, vocab_size)?;
        Ok(Self { engine, tokenizer })
    }

    #[pyo3(signature = (prompt, max_tokens=32, temperature=0.7))]
    fn generate(
        &mut self,
        prompt: String,
        max_tokens: usize,
        temperature: f32,
    ) -> PyResult<String> {
        let vocab_size = self.engine.forward_engine().config.vocab_size.max(1);
        let mut history = text_to_tokens(&prompt, self.tokenizer.as_deref(), vocab_size)?;
        let params = SamplingParams {
            temperature,
            ..Default::default()
        };

        let mut generated = Vec::with_capacity(max_tokens.min(256));
        let eos_id = self.tokenizer.as_deref().and_then(|t| t.eos_token_id());
        for _ in 0..max_tokens.min(256) {
            let tok = self
                .engine
                .step(&mut history, &params)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            generated.push(tok);
            if eos_id == Some(tok) {
                break;
            }
        }

        if let Some(tok) = self.tokenizer.as_deref() {
            let decoded = tok
                .decode(&generated)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            return Ok(decoded);
        }

        let tokens: Vec<String> = generated.iter().map(|t| format!("token_{t}")).collect();
        if prompt.is_empty() {
            Ok(tokens.join(" "))
        } else {
            Ok(format!("{prompt} {}", tokens.join(" ")))
        }
    }

    /// Embeds either `list[int]` (single vector), `str` (single vector), or `list[str]` (batch of vectors).
    #[pyo3(signature = (input, pooling="mean", normalize=true))]
    fn embed<'py>(
        &mut self,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        pooling: &str,
        normalize: bool,
    ) -> PyResult<PyObject> {
        let pool = parse_pooling(pooling)?;
        let vocab_size = self.engine.forward_engine().config.vocab_size.max(1);
        if let Ok(tokens) = input.extract::<Vec<u32>>() {
            let vec = self
                .engine
                .embed(&tokens, pool, normalize)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            return Ok(vec.into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(text) = input.extract::<String>() {
            let tokens = text_to_tokens(&text, self.tokenizer.as_deref(), vocab_size)?;
            let vec = self
                .engine
                .embed(&tokens, pool, normalize)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            return Ok(vec.into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(texts) = input.extract::<Vec<String>>() {
            let out = PyList::empty(py);
            for t in texts {
                let tokens = text_to_tokens(&t, self.tokenizer.as_deref(), vocab_size)?;
                let vec = self
                    .engine
                    .embed(&tokens, pool, normalize)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
                out.append(vec)?;
            }
            return Ok(out.into_any().unbind());
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "expected list[int], str, or list[str]",
        ))
    }
}

/// Supports both `embed(tokens_or_texts, model_path=...)` and `embed(model_path, texts)`.
#[pyfunction]
#[pyo3(signature = (first, second=None, model_path="tests/fixtures/bert", pooling="mean", normalize=true))]
fn embed<'py>(
    py: Python<'py>,
    first: &Bound<'py, PyAny>,
    second: Option<&Bound<'py, PyAny>>,
    model_path: &str,
    pooling: &str,
    normalize: bool,
) -> PyResult<PyObject> {
    if let (Ok(path_arg), Some(inputs)) = (first.extract::<String>(), second) {
        let (engine, tokenizer) = load_engine_and_tokenizer(&path_arg, 256)?;
        let mut py_eng = PyEngine { engine, tokenizer };
        return py_eng.embed(py, inputs, pooling, normalize);
    }
    let resolved_path = if let Some(sec) = second {
        sec.extract::<String>()
            .unwrap_or_else(|_| model_path.to_string())
    } else {
        model_path.to_string()
    };
    let (engine, tokenizer) = load_engine_and_tokenizer(&resolved_path, 256)?;
    let mut py_eng = PyEngine { engine, tokenizer };
    py_eng.embed(py, first, pooling, normalize)
}

#[pyfunction]
#[pyo3(signature = (port=8080, model_path=None, tls_cert=None, tls_key=None))]
fn start_server(
    port: u16,
    model_path: Option<String>,
    tls_cert: Option<String>,
    tls_key: Option<String>,
) -> PyResult<()> {
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let mut cfg = ServerConfig::new(port);
    cfg.model_path = model_path.map(PathBuf::from);
    cfg.tls_cert = tls_cert.map(PathBuf::from);
    cfg.tls_key = tls_key.map(PathBuf::from);

    rt.block_on(async {
        start_server_with_config(cfg)
            .await
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

#[pymodule]
fn _air_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_function(wrap_pyfunction!(embed, m)?)?;
    m.add_function(wrap_pyfunction!(start_server, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_python_crate_engine_and_embed() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/bert");
        let (mut eng, _) = load_engine_and_tokenizer(fixture.to_str().unwrap(), 256).expect("bert");
        let emb = eng
            .embed(&[1, 2, 3, 4], PoolingKind::Mean, true)
            .expect("embed");
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);

        assert!(load_engine_and_tokenizer("/nonexistent/model.gguf", 256).is_err());
        assert!(load_engine_and_tokenizer("mock.gguf", 256).is_ok());
    }
}
