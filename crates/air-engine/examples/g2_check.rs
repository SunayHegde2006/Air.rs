use air_core::ops::forward::PoolingKind;
use air_core::types::TokenId;
use air_engine::pipeline::ExecutionEngine;
use std::env;
use std::fs;
use std::path::PathBuf;

const ARCHS: [&str; 7] = [
    "llama",
    "gemma2",
    "gemma3",
    "qwen3_next",
    "deepseek_v2",
    "mamba2",
    "bert",
];

const LATEST_ARCHS: [&str; 7] = [
    "bonsai25", "inkling2", "gemma4", "llama4", "gpt_oss", "glm5", "lfm2",
];

fn parse_args() -> (PathBuf, PathBuf, bool, bool) {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut fixtures_dir: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut include_latest = false;
    let mut latest_only = false;
    let mut positional = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fixtures-dir" if i + 1 < args.len() => {
                fixtures_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--output-dir" if i + 1 < args.len() => {
                output_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--latest" => {
                latest_only = true;
                i += 1;
            }
            "--all" => {
                include_latest = true;
                i += 1;
            }
            other => {
                positional.push(PathBuf::from(other));
                i += 1;
            }
        }
    }

    let fdir = fixtures_dir
        .or_else(|| positional.first().cloned())
        .unwrap_or_else(|| PathBuf::from("tests/fixtures"));
    let odir = output_dir
        .or_else(|| positional.get(1).cloned())
        .unwrap_or_else(|| PathBuf::from("target/g2_out"));
    (fdir, odir, include_latest, latest_only)
}

fn load_input_ids(path: &std::path::Path) -> Vec<TokenId> {
    let raw = fs::read_to_string(path).expect("failed to read input_ids.json");
    if let Ok(nested) = serde_json::from_str::<Vec<Vec<TokenId>>>(&raw) {
        nested.into_iter().next().unwrap_or_default()
    } else {
        serde_json::from_str::<Vec<TokenId>>(&raw).expect("invalid input_ids.json")
    }
}

fn main() {
    let (fixtures_dir, output_dir, include_latest, latest_only) = parse_args();
    fs::create_dir_all(&output_dir).expect("failed to create output dir");

    let mut selected: Vec<&str> = Vec::new();
    if !latest_only {
        selected.extend_from_slice(&ARCHS);
    }
    if include_latest || latest_only {
        selected.extend_from_slice(&LATEST_ARCHS);
    }

    for arch in selected {
        let arch_dir = fixtures_dir.join(arch);
        let mut engine = ExecutionEngine::from_model_dir(&arch_dir)
            .unwrap_or_else(|e| panic!("failed to load {arch}: {e}"));
        let tokens = load_input_ids(&arch_dir.join("input_ids.json"));
        let logits = engine
            .forward_logits(&tokens)
            .unwrap_or_else(|e| panic!("forward_logits failed for {arch}: {e}"));

        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(output_dir.join(format!("{arch}_logits.bin")), &bytes)
            .unwrap_or_else(|e| panic!("failed to write logits for {arch}: {e}"));

        if arch == "bert" {
            let emb = engine
                .embed(&tokens, PoolingKind::Mean, true)
                .expect("bert embed failed");
            let payload = serde_json::json!({ "embedding": emb });
            fs::write(
                output_dir.join("bert_embedding.json"),
                serde_json::to_string(&payload).unwrap(),
            )
            .expect("failed to write bert_embedding.json");
        }
    }
}
