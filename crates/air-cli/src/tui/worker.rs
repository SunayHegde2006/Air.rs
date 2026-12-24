use crate::bench::run_benchmark_data;
use crate::tui::app::{ServerLogRow, WorkerCmd, WorkerEvent};
use crate::{
    ingest_multimodal_quiet, load_engine_and_tokenizer_quiet, parse_input_tokens,
    run_quantize_with_progress, select_speculative, LoadedModel,
};
use air_core::model::ModelHub;
use air_core::ops::forward::PoolingKind;
use air_core::text::chat_template::{ChatMessage, ChatTemplateFormatter};
use air_core::types::TokenId;
use air_engine::fsm_grammar::FsmGrammarEngine;
use air_engine::sampler::{Sampler, SamplingParams};
use air_server::{start_server_with_shutdown, RequestLogEvent, ServerConfig};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;
use tokio::runtime::Handle;
use tokio::sync::{mpsc as tokio_mpsc, oneshot, watch};

pub struct WorkerHandle {
    pub cmd_tx: Sender<WorkerCmd>,
    pub event_rx: Receiver<WorkerEvent>,
    join_handle: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn shutdown(mut self) {
        let _ = self.cmd_tx.send(WorkerCmd::StopServer);
        drop(self.cmd_tx);
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

pub fn spawn_worker(rt_handle: Handle) -> WorkerHandle {
    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();

    let join_handle = thread::spawn(move || {
        let mut loaded: Option<LoadedModel> = None;
        let mut server_shutdown: Option<watch::Sender<bool>> = None;
        let mut server_task: Option<tokio::task::JoinHandle<()>> = None;
        let active_server_gen = Arc::new(std::sync::atomic::AtomicU64::new(0));

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::LoadModel { path, speculative } => {
                    match load_engine_and_tokenizer_quiet(&path) {
                        Ok(mut lm) => {
                            let hidden = lm.engine.forward_engine().config.hidden_size;
                            let vocab = lm.engine.forward_engine().config.vocab_size;
                            let mut spec_name = speculative.clone();
                            if let Ok(strat) =
                                select_speculative(&speculative, hidden, vocab, false)
                            {
                                spec_name = strat.name().to_string();
                                lm.engine.set_speculative_strategy(strat);
                            }
                            let name = PathBuf::from(&path)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or(&path)
                                .to_string();
                            let arch = lm.chat_model_type.clone();
                            let has_tok = lm.tokenizer.is_some();
                            lm.engine.load_placement_overrides_default();
                            let config = Box::new(lm.engine.forward_engine().config.clone());
                            let rstats = lm.engine.runtime_stats();
                            loaded = Some(lm);
                            let _ = ev_tx.send(WorkerEvent::ModelLoaded {
                                path,
                                name,
                                arch,
                                vocab_size: vocab,
                                hidden_size: hidden,
                                speculative: spec_name,
                                has_tokenizer: has_tok,
                                config,
                            });
                            let _ = ev_tx.send(WorkerEvent::RuntimeStats(rstats));
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Load".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::Generate {
                    chat_model_type,
                    messages,
                    system_prompt,
                    attachments,
                    temperature,
                    top_k,
                    top_p,
                    max_tokens,
                    json_schema,
                    cancel,
                } => {
                    let Some(lm) = loaded.as_mut() else {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            context: "Generate".into(),
                            message: "No model loaded".into(),
                        });
                        continue;
                    };
                    let params = SamplingParams {
                        temperature,
                        top_k,
                        top_p,
                        ..Default::default()
                    };
                    let vocab = lm.engine.forward_engine().config.vocab_size.max(1);
                    if let Some(schema) = json_schema {
                        let mut fsm = FsmGrammarEngine::new(vocab);
                        fsm.set_json_schema(&schema);
                        lm.engine
                            .set_sampler(Sampler::with_grammar(params.clone(), fsm));
                    } else {
                        // Explicitly replace sampler so clearing a schema removes any prior FSM grammar.
                        lm.engine.set_sampler(Sampler::new(params.clone()));
                    }

                    let chat_msgs: Vec<ChatMessage> = messages
                        .into_iter()
                        .map(|(role, content)| ChatMessage { role, content })
                        .collect();
                    let full_prompt = match ChatTemplateFormatter::format_for_model(
                        &chat_model_type,
                        &chat_msgs,
                        (!system_prompt.trim().is_empty()).then_some(system_prompt.as_str()),
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Template".into(),
                                message: e.to_string(),
                            });
                            continue;
                        }
                    };
                    let mut history: Vec<TokenId> =
                        match parse_input_tokens(&full_prompt, lm.tokenizer.as_deref(), vocab) {
                            Ok(ids) => ids,
                            Err(e) => {
                                let _ = ev_tx.send(WorkerEvent::Error {
                                    context: "Tokenize".into(),
                                    message: e.to_string(),
                                });
                                continue;
                            }
                        };
                    let mut attach_err = None;
                    for att in &attachments {
                        let low = att.to_ascii_lowercase();
                        let (img, aud, vid) = if low.ends_with(".wav") || low.ends_with(".pcm") {
                            (None, Some(att.as_str()), None)
                        } else if low.ends_with(".rgb") || low.ends_with(".vid") {
                            (None, None, Some(att.as_str()))
                        } else {
                            (Some(att.as_str()), None, None)
                        };
                        match ingest_multimodal_quiet(img, aud, vid) {
                            Ok(extra) => {
                                for mt in extra {
                                    history.push(mt % vocab as u32);
                                }
                            }
                            Err(e) => {
                                attach_err = Some(format!("{att}: {e}"));
                                break;
                            }
                        }
                    }
                    if let Some(msg) = attach_err {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            context: "Attachment".into(),
                            message: msg,
                        });
                        continue;
                    }
                    if history.is_empty() {
                        history.push(1 % vocab as u32);
                    }
                    let eos = lm.tokenizer.as_deref().and_then(|t| t.eos_token_id());
                    let t0 = Instant::now();
                    let mut generated = 0usize;
                    let mut cancelled = false;
                    let mut failed = false;
                    for _ in 0..max_tokens.max(1) {
                        if cancel.load(Ordering::Relaxed) {
                            cancelled = true;
                            break;
                        }
                        match lm.engine.step(&mut history, &params) {
                            Ok(tok) => {
                                generated += 1;
                                let piece = if let Some(t) = lm.tokenizer.as_deref() {
                                    t.decode(&[tok]).unwrap_or_else(|_| format!(" {tok}"))
                                } else {
                                    format!("token_{tok} ")
                                };
                                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                                let _ = ev_tx.send(WorkerEvent::Token {
                                    text: piece,
                                    tok_per_sec: generated as f64 / dt,
                                });
                                if eos == Some(tok) {
                                    break;
                                }
                            }
                            Err(e) => {
                                failed = true;
                                let _ = ev_tx.send(WorkerEvent::Error {
                                    context: "Decode".into(),
                                    message: e.to_string(),
                                });
                                break;
                            }
                        }
                    }
                    if !failed {
                        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                        let _ = ev_tx.send(WorkerEvent::GenerationDone {
                            tokens: generated,
                            elapsed_secs: elapsed,
                            tok_per_sec: generated as f64 / elapsed,
                            cancelled,
                        });
                        let _ = ev_tx.send(WorkerEvent::RuntimeStats(lm.engine.runtime_stats()));
                    }
                }
                WorkerCmd::PullModel { spec, cancel } => {
                    let res = ModelHub::new().and_then(|hub| {
                        let tx = ev_tx.clone();
                        let s = spec.clone();
                        hub.resolve_model_with_progress(&spec, Some(&cancel), move |done, total| {
                            let _ = tx.send(WorkerEvent::PullProgress {
                                spec: s.clone(),
                                downloaded: done,
                                total,
                            });
                        })
                    });
                    match res {
                        Ok(p) => {
                            let _ = ev_tx.send(WorkerEvent::PullDone {
                                spec,
                                path: p.display().to_string(),
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Pull".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::Quantize {
                    input,
                    output,
                    format,
                    cancel,
                } => {
                    let tx = ev_tx.clone();
                    match run_quantize_with_progress(
                        &input,
                        &output,
                        format.cli_name(),
                        Some(&cancel),
                        move |tensor, index, total| {
                            let _ = tx.send(WorkerEvent::QuantProgress {
                                tensor: tensor.to_string(),
                                index,
                                total,
                            });
                        },
                    ) {
                        Ok((tensors, bytes, manifest)) => {
                            let _ = ev_tx.send(WorkerEvent::QuantDone {
                                output,
                                manifest,
                                bytes,
                                tensors,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Quantize".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::RunBench { model, iterations } => {
                    match run_benchmark_data(model.as_deref(), iterations) {
                        Ok(res) => {
                            let _ = ev_tx.send(WorkerEvent::BenchDone(res));
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Bench".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::EvalPerplexity {
                    model,
                    file,
                    context,
                    chunks,
                    cancel,
                } => {
                    let lm_res = if loaded.is_some() {
                        Ok(())
                    } else {
                        load_engine_and_tokenizer_quiet(&model).map(|m| loaded = Some(m))
                    };
                    if let Err(e) = lm_res {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            context: "Perplexity".into(),
                            message: e.to_string(),
                        });
                        continue;
                    }
                    let Some(lm) = loaded.as_mut() else { continue };
                    let raw = match std::fs::read_to_string(&file) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Perplexity".into(),
                                message: e.to_string(),
                            });
                            continue;
                        }
                    };
                    let vocab = lm.engine.forward_engine().config.vocab_size.max(1);
                    let tokens = match parse_input_tokens(&raw, lm.tokenizer.as_deref(), vocab) {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Perplexity".into(),
                                message: e.to_string(),
                            });
                            continue;
                        }
                    };
                    let ctx = context.max(2);
                    let all_chunks: Vec<Vec<TokenId>> = tokens
                        .chunks(ctx)
                        .take(chunks.max(1))
                        .filter(|c| c.len() >= 2)
                        .map(|c| c.to_vec())
                        .collect();
                    let total = all_chunks.len().max(1);
                    let mut nll_sum = 0.0f64;
                    let mut count = 0usize;
                    let mut last_err = None;
                    let mut cancelled = false;
                    for (i, ch) in all_chunks.iter().enumerate() {
                        if cancel.load(Ordering::Relaxed) {
                            cancelled = true;
                            break;
                        }
                        match lm.engine.eval_perplexity(std::slice::from_ref(ch)) {
                            Ok(ppl_i) => {
                                nll_sum += ppl_i.max(1.0).ln();
                                count += 1;
                                let avg_ppl = (nll_sum / count as f64).exp();
                                let _ = ev_tx.send(WorkerEvent::PplProgress {
                                    chunk: i + 1,
                                    total,
                                    ppl: avg_ppl,
                                });
                            }
                            Err(e) => {
                                last_err = Some(e.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(msg) = last_err {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            context: "Perplexity".into(),
                            message: msg,
                        });
                    } else if cancelled {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            context: "Perplexity".into(),
                            message: "Cancelled".into(),
                        });
                    } else if count > 0 {
                        let _ = ev_tx.send(WorkerEvent::PplDone {
                            chunks: count,
                            ppl: (nll_sum / count as f64).exp(),
                        });
                    } else {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            context: "Perplexity".into(),
                            message: "Input file yielded zero valid chunks".into(),
                        });
                    }
                }
                WorkerCmd::RunEmbed {
                    model,
                    text_a,
                    text_b,
                    pooling,
                    normalize,
                } => {
                    if loaded.is_none() {
                        match load_engine_and_tokenizer_quiet(&model) {
                            Ok(m) => loaded = Some(m),
                            Err(e) => {
                                let _ = ev_tx.send(WorkerEvent::Error {
                                    context: "Embed".into(),
                                    message: e.to_string(),
                                });
                                continue;
                            }
                        }
                    }
                    let Some(lm) = loaded.as_mut() else { continue };
                    let pool = match pooling.as_str() {
                        "cls" => PoolingKind::Cls,
                        "last" => PoolingKind::Last,
                        _ => PoolingKind::Mean,
                    };
                    let vocab = lm.engine.forward_engine().config.vocab_size.max(1);
                    let res = (|| -> air_core::error::Result<_> {
                        let ta = parse_input_tokens(&text_a, lm.tokenizer.as_deref(), vocab)?;
                        let tb = parse_input_tokens(&text_b, lm.tokenizer.as_deref(), vocab)?;
                        let ea = lm.engine.embed(&ta, pool, normalize)?;
                        let eb = lm.engine.embed(&tb, pool, normalize)?;
                        let na: f32 = ea.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let nb: f32 = eb.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let dot: f32 = ea.iter().zip(eb.iter()).map(|(a, b)| a * b).sum();
                        let cos = if na > 0.0 && nb > 0.0 {
                            dot / (na * nb)
                        } else {
                            0.0
                        };
                        Ok((ea.len(), na, nb, cos))
                    })();
                    match res {
                        Ok((dim, norm_a, norm_b, cosine)) => {
                            let _ = ev_tx.send(WorkerEvent::EmbedDone {
                                dim,
                                norm_a,
                                norm_b,
                                cosine,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Embed".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::StartServer {
                    host,
                    port,
                    model_path,
                    tls_cert,
                    tls_key,
                    api_keys,
                    rate_limit_rpm,
                } => {
                    if let Some(prev) = server_shutdown.take() {
                        let _ = prev.send(true);
                    }
                    if let Some(prev_jh) = server_task.take() {
                        let _ = rt_handle.block_on(prev_jh);
                    }
                    let my_gen = active_server_gen.fetch_add(1, Ordering::Relaxed) + 1;
                    let gen_ref = Arc::clone(&active_server_gen);
                    let (sh_tx, sh_rx) = watch::channel(false);
                    let (log_tx, mut log_rx) = tokio_mpsc::channel::<RequestLogEvent>(64);
                    let (ready_tx, ready_rx) = oneshot::channel::<std::net::SocketAddr>();
                    server_shutdown = Some(sh_tx);

                    let mut cfg = ServerConfig::new(port);
                    cfg.model_path = model_path.map(PathBuf::from);
                    cfg.tls_cert = tls_cert.map(PathBuf::from);
                    cfg.tls_key = tls_key.map(PathBuf::from);
                    cfg.api_keys = api_keys;
                    cfg.rate_limit_rpm = rate_limit_rpm;

                    let tx_ev = ev_tx.clone();
                    let tx_log = ev_tx.clone();
                    let tx_ready = ev_tx.clone();
                    server_task = Some(rt_handle.spawn(async move {
                        let fwd = tokio::spawn(async move {
                            while let Some(ev) = log_rx.recv().await {
                                let _ = tx_log.send(WorkerEvent::ServerLog(ServerLogRow {
                                    timestamp_secs: ev.timestamp_secs,
                                    method: ev.method,
                                    path: ev.path,
                                    status: ev.status,
                                    latency_ms: ev.latency_ms,
                                }));
                            }
                        });
                        let ready_watcher = tokio::spawn(async move {
                            if let Ok(addr) = ready_rx.await {
                                let _ = tx_ready.send(WorkerEvent::ServerStarted {
                                    bound_addr: addr.to_string(),
                                });
                            }
                        });
                        let res = start_server_with_shutdown(
                            &host,
                            cfg,
                            sh_rx,
                            Some(log_tx),
                            Some(ready_tx),
                        )
                        .await;
                        ready_watcher.abort();
                        fwd.abort();
                        let is_current = gen_ref.load(Ordering::Relaxed) == my_gen;
                        match res {
                            Ok(_) if is_current => {
                                let _ = tx_ev.send(WorkerEvent::ServerStopped);
                            }
                            Err(e) if is_current => {
                                let _ = tx_ev.send(WorkerEvent::Error {
                                    context: "Server".into(),
                                    message: e.to_string(),
                                });
                            }
                            _ => {}
                        }
                    }));
                }
                WorkerCmd::StopServer => {
                    if let Some(tx) = server_shutdown.take() {
                        let _ = tx.send(true);
                    }
                    if let Some(jh) = server_task.take() {
                        let _ = rt_handle.block_on(jh);
                    } else {
                        let _ = ev_tx.send(WorkerEvent::ServerStopped);
                    }
                }
                WorkerCmd::ProbeHarness {
                    harness_id,
                    host,
                    port,
                    model_id,
                    api_key,
                } => {
                    if let Some(spec) = crate::tui::connect::HARNESSES
                        .iter()
                        .find(|h| h.id == harness_id)
                    {
                        let status = match crate::tui::connect::probe_harness(
                            spec, &host, port, &model_id, &api_key,
                        ) {
                            Ok(s) => s,
                            Err(e) => e,
                        };
                        let _ = ev_tx.send(WorkerEvent::HarnessProbed { harness_id, status });
                    }
                }
                WorkerCmd::RunTune {
                    model_path,
                    tokens_per_run,
                    cancel,
                } => {
                    let tx_p = ev_tx.clone();
                    match crate::tui::tune::run_tuning_sweep(
                        model_path.as_deref(),
                        tokens_per_run,
                        Some(&cancel),
                        |idx, total, label, eta_secs| {
                            let _ = tx_p.send(WorkerEvent::TuneProgress {
                                idx,
                                total,
                                label: label.to_string(),
                                eta_secs,
                            });
                        },
                    ) {
                        Ok(report) => {
                            let _ = ev_tx.send(WorkerEvent::TuneDone(report));
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Tune".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::SetDrafter {
                    strategy,
                    checkpoint,
                } => {
                    if let Some(lm) = loaded.as_mut() {
                        let h = lm.engine.forward_engine().config.hidden_size;
                        let v = lm.engine.forward_engine().config.vocab_size;
                        if let Ok(strat) = select_speculative(&strategy, h, v, false) {
                            lm.engine.set_speculative_strategy(strat);
                            if let Some(ref cp) = checkpoint {
                                match lm.engine.load_draft_checkpoint(std::path::Path::new(cp)) {
                                    Ok(true) => {}
                                    Ok(false) => {
                                        let _ = ev_tx.send(WorkerEvent::Error {
                                            context: "Drafter".into(),
                                            message: format!("No matching tensors in '{cp}'"),
                                        });
                                        continue;
                                    }
                                    Err(e) => {
                                        let _ = ev_tx.send(WorkerEvent::Error {
                                            context: "Drafter".into(),
                                            message: e.to_string(),
                                        });
                                        continue;
                                    }
                                }
                            }
                            let _ = ev_tx.send(WorkerEvent::DrafterSwapped {
                                strategy: lm.engine.speculative_strategy().name().to_string(),
                                has_weights: lm.engine.speculative_has_real_weights(),
                                checkpoint,
                            });
                        }
                    } else {
                        let _ = ev_tx.send(WorkerEvent::DrafterSwapped {
                            strategy,
                            has_weights: checkpoint.is_some(),
                            checkpoint,
                        });
                    }
                }
                WorkerCmd::ApplyPlacement(plan) => {
                    if let Some(lm) = loaded.as_mut() {
                        lm.engine.set_placement_plan(Some(plan));
                        let _ = ev_tx.send(WorkerEvent::RuntimeStats(lm.engine.runtime_stats()));
                    }
                }
                WorkerCmd::HfSearch { query } => {
                    let res = ModelHub::new().and_then(|hub| hub.search_hf_models(&query, 20));
                    match res {
                        Ok(repos) => {
                            let _ = ev_tx.send(WorkerEvent::HfSearchDone { query, repos });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "HF Search".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::HfFetchBundle { repo_id } => {
                    let res = ModelHub::new().and_then(|hub| hub.fetch_hf_repo_bundle(&repo_id));
                    match res {
                        Ok(bundle) => {
                            let _ = ev_tx.send(WorkerEvent::HfBundleReady(bundle));
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "HF Bundle".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::HfDownloadBundle {
                    repo_id,
                    files,
                    attach_to_drafter,
                    cancel,
                } => {
                    let res = ModelHub::new().and_then(|hub| {
                        let tx = ev_tx.clone();
                        hub.download_bundle_with_progress(
                            &repo_id,
                            &files,
                            Some(&cancel),
                            move |fname, idx, total_files, done, total| {
                                let _ = tx.send(WorkerEvent::HfDownloadProgress {
                                    file: format!("[{idx}/{total_files}] {fname}"),
                                    downloaded: done,
                                    total,
                                });
                            },
                        )
                    });
                    match res {
                        Ok(dir) => {
                            let _ = ev_tx.send(WorkerEvent::HfDownloadDone {
                                repo_id,
                                dir: dir.display().to_string(),
                                attach_to_drafter,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error {
                                context: "Download".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
            }
        }
        if let Some(tx) = server_shutdown.take() {
            let _ = tx.send(true);
        }
        if let Some(jh) = server_task.take() {
            let _ = rt_handle.block_on(jh);
        }
    });

    WorkerHandle {
        cmd_tx,
        event_rx: ev_rx,
        join_handle: Some(join_handle),
    }
}
