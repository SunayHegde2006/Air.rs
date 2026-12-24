//! Strata-style Tuning runner: sweeps real speculative & gamma candidates on the loaded model
//! (or built-in engine), reports live progress + ETA, never overwrites saved settings on stop,
//! and atomically writes `~/.air-rs/tuning.json` only after all measurements finish.

use crate::load_engine_and_tokenizer_quiet;
use crate::select_speculative;
use air_core::error::{AirError, Result};
use air_engine::pipeline::ExecutionEngine;
use air_engine::sampler::SamplingParams;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct TuneCandidate {
    pub label: &'static str,
    pub speculative: &'static str,
    pub gamma: usize,
}

pub const TUNE_CANDIDATES: &[TuneCandidate] = &[
    TuneCandidate {
        label: "Baseline (no spec, γ=0)",
        speculative: "ngram",
        gamma: 0,
    },
    TuneCandidate {
        label: "N-gram (γ=2)",
        speculative: "ngram",
        gamma: 2,
    },
    TuneCandidate {
        label: "N-gram (γ=4)",
        speculative: "ngram",
        gamma: 4,
    },
    TuneCandidate {
        label: "EAGLE-2 (γ=4)",
        speculative: "eagle",
        gamma: 4,
    },
    TuneCandidate {
        label: "EAGLE-3 (γ=4)",
        speculative: "eagle3",
        gamma: 4,
    },
    TuneCandidate {
        label: "DFlash (γ=4)",
        speculative: "dflash",
        gamma: 4,
    },
];

#[derive(Debug, Clone)]
pub struct TuneMeasurement {
    pub label: String,
    pub speculative: String,
    pub gamma: usize,
    pub tokens: usize,
    pub elapsed_secs: f64,
    pub tok_per_sec: f64,
    pub delta_vs_baseline_pct: f64,
}

#[derive(Debug, Clone)]
pub struct TuneReport {
    pub model: String,
    pub winner: TuneMeasurement,
    pub measurements: Vec<TuneMeasurement>,
    pub saved_path: String,
}

pub fn tuning_file_path() -> PathBuf {
    if let Some(home) = air_core::home_dir() {
        return home.join(".air-rs").join("tuning.json");
    }
    PathBuf::from(".air-rs/tuning.json")
}

/// Runs all 6 tuning measurements cleanly. If `cancel` is set, aborts without saving anything.
pub fn run_tuning_sweep<F>(
    model_path: Option<&str>,
    tokens_per_run: usize,
    cancel: Option<&Arc<AtomicBool>>,
    on_progress: F,
) -> Result<Option<TuneReport>>
where
    F: FnMut(usize, usize, &str, Option<f64>),
{
    let dest = tuning_file_path();
    run_tuning_sweep_to_path(model_path, tokens_per_run, &dest, cancel, on_progress)
}

/// Same as [`run_tuning_sweep`], writing the atomic JSON report to `dest` only on completion.
pub fn run_tuning_sweep_to_path<F>(
    model_path: Option<&str>,
    tokens_per_run: usize,
    dest: &std::path::Path,
    cancel: Option<&Arc<AtomicBool>>,
    mut on_progress: F,
) -> Result<Option<TuneReport>>
where
    F: FnMut(usize, usize, &str, Option<f64>),
{
    let n_tokens = tokens_per_run.max(4);
    let total = TUNE_CANDIDATES.len();
    let mut engine = match model_path.filter(|s| !s.trim().is_empty()) {
        Some(p) => load_engine_and_tokenizer_quiet(p)?.engine,
        None => ExecutionEngine::new(256, 256),
    };
    let model_label = model_path
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("in-memory-256")
        .to_string();

    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut results: Vec<TuneMeasurement> = Vec::with_capacity(total);
    let mut baseline_tps = 0.0f64;
    let sweep_t0 = Instant::now();

    for (idx, cand) in TUNE_CANDIDATES.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None); // Nothing saved — exact Strata safety guarantee!
        }
        let eta = if idx == 0 {
            None
        } else {
            let avg_per = sweep_t0.elapsed().as_secs_f64() / idx as f64;
            Some(avg_per * (total - idx) as f64)
        };
        on_progress(idx, total, cand.label, eta);

        let hidden = engine.forward_engine().config.hidden_size;
        let vocab = engine.forward_engine().config.vocab_size;
        if let Ok(strat) = select_speculative(cand.speculative, hidden, vocab, false) {
            engine.set_speculative_strategy(strat);
        }
        engine.set_speculative_gamma(cand.gamma);
        engine.reset_cache();

        // Warmup 1 step so allocations/caches settle before timing.
        let mut warm_hist = vec![1u32, 2];
        let _ = engine.step(&mut warm_hist, &params);
        engine.reset_cache();

        let mut history = vec![1u32, 3, 5];
        let t0 = Instant::now();
        let mut generated = 0usize;
        for _ in 0..n_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok(None);
            }
            engine.step(&mut history, &params)?;
            generated += 1;
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let tps = generated as f64 / elapsed;
        if idx == 0 {
            baseline_tps = tps.max(1e-6);
        }
        let delta = ((tps - baseline_tps) / baseline_tps) * 100.0;
        results.push(TuneMeasurement {
            label: cand.label.to_string(),
            speculative: cand.speculative.to_string(),
            gamma: cand.gamma,
            tokens: generated,
            elapsed_secs: elapsed,
            tok_per_sec: tps,
            delta_vs_baseline_pct: delta,
        });
    }

    let winner = results
        .iter()
        .max_by(|a, b| a.tok_per_sec.total_cmp(&b.tok_per_sec))
        .cloned()
        .unwrap();

    let report = TuneReport {
        model: model_label,
        winner,
        measurements: results,
        saved_path: dest.display().to_string(),
    };
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = dest.with_extension("json.tmp");
    let payload = json!({
        "model": report.model,
        "saved_path": report.saved_path,
        "winner": {
            "label": report.winner.label,
            "speculative": report.winner.speculative,
            "gamma": report.winner.gamma,
            "tokens": report.winner.tokens,
            "elapsed_secs": report.winner.elapsed_secs,
            "tok_per_sec": report.winner.tok_per_sec,
            "delta_vs_baseline_pct": report.winner.delta_vs_baseline_pct,
        },
        "measurements": report.measurements.iter().map(|m| json!({
            "label": m.label,
            "speculative": m.speculative,
            "gamma": m.gamma,
            "tokens": m.tokens,
            "elapsed_secs": m.elapsed_secs,
            "tok_per_sec": m.tok_per_sec,
            "delta_vs_baseline_pct": m.delta_vs_baseline_pct,
        })).collect::<Vec<_>>(),
    });
    let text = serde_json::to_string_pretty(&payload)
        .map_err(|e| AirError::Other(format!("failed to serialize tuning report: {e}")))?;
    fs::write(&tmp, text)?;
    fs::rename(&tmp, dest)?;
    on_progress(total, total, "Saved winner", Some(0.0));
    Ok(Some(report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tuning_sweep_runs_all_6_and_cancel_leaves_nothing() {
        let tmp_path =
            std::env::temp_dir().join(format!("air_rs_tune_test_{}.json", std::process::id()));
        let _ = fs::remove_file(&tmp_path);

        let cancel = Arc::new(AtomicBool::new(true));
        let aborted =
            run_tuning_sweep_to_path(None, 4, &tmp_path, Some(&cancel), |_, _, _, _| {}).unwrap();
        assert!(
            aborted.is_none(),
            "cancelled sweep must return None without saving"
        );
        assert!(
            !tmp_path.exists(),
            "cancelled sweep must not write tuning file"
        );

        let mut ticks = 0usize;
        let report = run_tuning_sweep_to_path(None, 4, &tmp_path, None, |_, _, _, _| ticks += 1)
            .unwrap()
            .expect("completed sweep returns report");
        assert_eq!(report.measurements.len(), 6);
        assert!(report.winner.tok_per_sec > 0.0);
        assert!(ticks >= 6);
        assert!(tmp_path.exists(), "completed sweep must write tuning file");
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&tmp_path).unwrap()).unwrap();
        assert_eq!(parsed["measurements"].as_array().unwrap().len(), 6);
        let _ = fs::remove_file(&tmp_path);
    }
}
