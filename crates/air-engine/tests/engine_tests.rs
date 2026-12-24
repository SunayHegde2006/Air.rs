use air_core::arch::primitives::{Ffn, Flags, Mixer};
use air_core::ops::forward::PoolingKind;
use air_core::types::TokenId;
use air_engine::fsm_grammar::FsmGrammarEngine;
use air_engine::lora::{AdapterCache, AdapterId, LoraAdapter, LoraLinear, MultiLoraPool};
use air_engine::pipeline::ExecutionEngine;
use air_engine::sampler::{Sampler, SamplingParams};
use air_engine::speculative::{
    auto_select_strategy, DFlashStrategy, DSparkStrategy, Eagle2Strategy, LookaheadStrategy,
    MedusaStrategy, MtpStrategy, NgramStrategy, SpeculativeStrategy,
};
use air_engine::DecodeExecutor;
use air_uqe::SubBitQuantizer;
use std::path::PathBuf;

fn fixtures_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn load_input_ids(path: &std::path::Path) -> Vec<TokenId> {
    let raw = std::fs::read_to_string(path).unwrap();
    let nested: Vec<Vec<TokenId>> = serde_json::from_str(&raw).unwrap();
    nested.into_iter().next().unwrap()
}

fn load_ref_logits(path: &std::path::Path) -> Vec<f32> {
    let raw = std::fs::read_to_string(path).unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut flat = Vec::new();
    for batch in v["logits"].as_array().unwrap() {
        for row in batch.as_array().unwrap() {
            for val in row.as_array().unwrap() {
                flat.push(val.as_f64().unwrap() as f32);
            }
        }
    }
    flat
}

fn load_ref_logits_bin(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn test_execution_engine_step() {
    let mut engine = ExecutionEngine::new(100, 16);
    let mut history = vec![1, 2, 3];
    let params = SamplingParams::default();
    let token = engine.step(&mut history, &params).unwrap();
    assert_eq!(history.len(), 4);
    assert_eq!(history.last(), Some(&token));
    assert!((token as usize) < 100);
}

#[test]
fn test_g2_golden_all_7_architectures_via_execution_engine() {
    let root = fixtures_root();
    let archs = [
        "llama",
        "gemma2",
        "gemma3",
        "qwen3_next",
        "deepseek_v2",
        "mamba2",
        "bert",
    ];

    for arch in archs {
        let dir = root.join(arch);
        let engine = ExecutionEngine::from_model_dir(&dir)
            .unwrap_or_else(|e| panic!("failed to load {arch}: {e}"));
        let tokens = load_input_ids(&dir.join("input_ids.json"));
        let ref_logits = load_ref_logits(&dir.join("ref_logits.json"));

        let actual = engine.forward_logits(&tokens).unwrap();
        assert_eq!(
            actual.len(),
            ref_logits.len(),
            "{arch} logit length mismatch"
        );
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "{arch} produced non-finite logits"
        );

        let max_ref = ref_logits.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let max_abs = actual
            .iter()
            .zip(ref_logits.iter())
            .fold(0.0_f32, |m, (&a, &r)| m.max((a - r).abs()));
        let max_rel = max_abs / max_ref.max(1e-5);

        assert!(
            max_abs < 2e-2 && max_rel < 5e-3,
            "{arch} failed G2: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}"
        );
    }
}

#[test]
fn test_bert_embed_pooling_and_unit_normalization() {
    let dir = fixtures_root().join("bert");
    let mut engine = ExecutionEngine::from_model_dir(&dir).unwrap();
    let tokens = load_input_ids(&dir.join("input_ids.json"));

    let ref_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ref_embedding.json")).unwrap())
            .unwrap();
    let ref_mean: Vec<f32> = ref_json["mean_embedding"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let ref_cls: Vec<f32> = ref_json["cls_embedding"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();

    let mean_emb = engine.embed(&tokens, PoolingKind::Mean, true).unwrap();
    let mean_norm: f32 = mean_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((mean_norm - 1.0).abs() < 1e-5, "mean norm={mean_norm}");
    let mean_cos: f32 = mean_emb
        .iter()
        .zip(ref_mean.iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!(mean_cos > 0.99999, "mean cosine={mean_cos}");

    let cls_emb = engine.embed(&tokens, PoolingKind::Cls, true).unwrap();
    let cls_norm: f32 = cls_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((cls_norm - 1.0).abs() < 1e-5, "cls norm={cls_norm}");
    let cls_cos: f32 = cls_emb.iter().zip(ref_cls.iter()).map(|(a, b)| a * b).sum();
    assert!(cls_cos > 0.99999, "cls cosine={cls_cos}");
}

#[test]
fn test_sampler_top_k_top_p_min_p_and_greedy() {
    // Greedy mode (temperature == 0.0)
    let greedy = SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: Some(42),
    };
    let mut logits = vec![0.1, 3.5, 1.2, -0.5];
    assert_eq!(Sampler::sample(&mut logits, &[], &greedy), 1);

    // Top-K filtering: only top 2 tokens [2, 4] remain eligible
    let top_k_params = SamplingParams {
        temperature: 1.0,
        top_k: 2,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: Some(7),
    };
    let mut dist_logits = vec![0.0, 0.5, 5.0, 0.2, 4.0];
    let dist = Sampler::filtered_distribution(&mut dist_logits, &[], &top_k_params);
    assert_eq!(dist.len(), 2);
    assert_eq!(dist[0].0, 2);
    assert_eq!(dist[1].0, 4);

    // Top-P (nucleus) filtering: if top token already has prob > 0.85, top_p=0.8 keeps only 1 token
    let top_p_params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.8,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: Some(9),
    };
    let mut nucleus_logits = vec![0.0, 10.0, 0.0, 0.0];
    let nucleus = Sampler::filtered_distribution(&mut nucleus_logits, &[], &top_p_params);
    assert_eq!(nucleus.len(), 1);
    assert_eq!(nucleus[0].0, 1);

    // Min-P filtering: drops tokens below min_p * max_prob
    let min_p_params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.2,
        repetition_penalty: 1.0,
        seed: Some(11),
    };
    let mut minp_logits = vec![4.0, 3.5, 0.0, -5.0]; // exp(4)~54.6, exp(3.5)~33.1, exp(0)=1 (<0.2*54.6)
    let minp = Sampler::filtered_distribution(&mut minp_logits, &[], &min_p_params);
    assert_eq!(minp.len(), 2);
    assert!(minp.iter().all(|&(id, _)| id == 0 || id == 1));

    // Repetition penalty reduces repeated token's score
    let rep_params = SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 2.0,
        seed: Some(1),
    };
    let mut rep_logits = vec![2.0, 1.5]; // token 0 is penalized to 1.0 < 1.5
    assert_eq!(Sampler::sample(&mut rep_logits, &[0], &rep_params), 1);
}

#[test]
fn test_fsm_grammar_choice_regex_and_json_schema() {
    // 1. Choice enforcement inside Sampler::sample_next
    let vocab = vec![
        "</s>".to_string(),
        "yes".to_string(),
        "no".to_string(),
        "maybe".to_string(),
        "y".to_string(),
        "es".to_string(),
    ];
    let mut fsm = FsmGrammarEngine::new(vocab.len()).with_vocab(vocab);
    fsm.set_choice(vec!["yes".to_string(), "no".to_string()]);
    fsm.update_allowed_tokens(&[]);
    assert!(!fsm.allowed_tokens[0]); // EOS invalid before match
    assert!(fsm.allowed_tokens[1]); // "yes"
    assert!(fsm.allowed_tokens[2]); // "no"
    assert!(!fsm.allowed_tokens[3]); // "maybe" masked!
    assert!(fsm.allowed_tokens[4]); // "y" prefix of "yes"
    assert!(!fsm.allowed_tokens[5]); // "es" invalid at start

    // Even if "maybe" has highest logit (100.0), Sampler + FSM must pick an allowed token
    let mut sampler = Sampler::with_grammar(
        SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        fsm,
    );
    let mut logits = vec![0.0, 1.0, 0.5, 100.0, 0.2, 50.0];
    let tok = sampler.sample_next(&mut logits, &[]);
    assert_eq!(tok, 1); // "yes" selected, "maybe" and "es" masked to -inf

    // 2. Regex constraint
    let rx_vocab = vec![
        "</s>".to_string(),
        "ab".to_string(),
        "12".to_string(),
        "-".to_string(),
        "34".to_string(),
    ];
    let mut rx_fsm = FsmGrammarEngine::new(rx_vocab.len()).with_vocab(rx_vocab);
    rx_fsm.set_regex(r"\d{2}-\d{2}");
    rx_fsm.update_allowed_tokens(&[]);
    assert!(!rx_fsm.allowed_tokens[1]); // "ab" rejected
    assert!(rx_fsm.allowed_tokens[2]); // "12" valid
    assert!(!rx_fsm.allowed_tokens[3]); // "-" rejected before digits

    rx_fsm.update_allowed_tokens(&[2]); // "12"
    assert!(rx_fsm.allowed_tokens[3]); // "-" now required
    assert!(!rx_fsm.allowed_tokens[4]); // "34" rejected before "-"

    rx_fsm.update_allowed_tokens(&[2, 3, 4]); // "12-34"
    assert!(rx_fsm.allowed_tokens[0]); // EOS valid at complete match
    assert!(!rx_fsm.allowed_tokens[4]); // extra digits rejected

    // 3. JSON Schema constraint (object with required keys & integer type)
    let json_vocab = vec![
        "</s>".to_string(),
        "{".to_string(),
        "}".to_string(),
        "\"id\"".to_string(),
        "\"extra\"".to_string(),
        ":".to_string(),
        "42".to_string(),
        "\"str\"".to_string(),
        ",".to_string(),
    ];
    let schema = r#"{
        "type": "object",
        "properties": { "id": { "type": "integer" } },
        "required": ["id"],
        "additionalProperties": false
    }"#;
    let mut jf = FsmGrammarEngine::new(json_vocab.len()).with_vocab(json_vocab);
    jf.set_json_schema(schema);

    jf.update_allowed_tokens(&[]);
    assert!(jf.allowed_tokens[1]); // "{"
    assert!(!jf.allowed_tokens[6]); // "42" not allowed at root

    jf.update_allowed_tokens(&[1]); // "{"
    assert!(!jf.allowed_tokens[2]); // "}" disallowed while required "id" missing
    assert!(jf.allowed_tokens[3]); // "\"id\"" allowed
    assert!(!jf.allowed_tokens[4]); // "\"extra\"" disallowed by additionalProperties: false

    jf.update_allowed_tokens(&[1, 3, 5]); // "{\"id\":"
    assert!(jf.allowed_tokens[6]); // 42 integer allowed
    assert!(!jf.allowed_tokens[7]); // "\"str\"" string rejected for integer field

    jf.update_allowed_tokens(&[1, 3, 5, 6, 2]); // "{\"id\":42}"
    assert!(jf.allowed_tokens[0]); // EOS allowed once valid complete JSON object!
}

#[test]
fn test_speculative_strategies_auto_select_and_auto_disable() {
    // auto_select_strategy per 16.md
    assert_eq!(
        auto_select_strategy(8 * 1024 * 1024 * 1024, true, 4096).name(),
        "MTP"
    );
    assert_eq!(
        auto_select_strategy(8 * 1024 * 1024 * 1024, false, 4096).name(),
        "EAGLE-2"
    );
    assert_eq!(
        auto_select_strategy(256 * 1024 * 1024, false, 1024).name(),
        "DSpark"
    );
    assert_eq!(
        auto_select_strategy(32 * 1024 * 1024, false, 1024).name(),
        "N-gram"
    );

    // N-gram finds real repeated patterns (no `(last + i + 1)` stub)
    let mut ngram = NgramStrategy::new(2);
    let cold = ngram.generate_draft(&[10, 20, 30], 3);
    assert!(cold.is_empty());
    let warm = ngram.generate_draft(&[10, 20, 30, 40, 10, 20], 2);
    assert_eq!(warm, vec![30, 40]);

    // Lookahead builds n-gram pool from trajectories
    let mut lookahead = LookaheadStrategy::default();
    lookahead.add_trajectory(&[5, 6, 7, 8]);
    let lh_draft = lookahead.generate_draft(&[5], 3);
    assert_eq!(lh_draft, vec![6, 7, 8]);

    // Neural drafters produce real non-stub drafts conditioned on hidden state
    let hidden = vec![0.25_f32; 32];
    let mut eagle = Eagle2Strategy::with_dims(4, 32, 256);
    assert_eq!(
        eagle
            .generate_draft_with_hidden(&[1, 2], Some(&hidden), 4)
            .len(),
        4
    );

    let mut medusa = MedusaStrategy::with_dims(4, 32, 256);
    assert_eq!(
        medusa
            .generate_draft_with_hidden(&[1, 2], Some(&hidden), 4)
            .len(),
        4
    );

    let mut mtp = MtpStrategy::with_dims(4, 32, 256);
    assert_eq!(
        mtp.generate_draft_with_hidden(&[1, 2], Some(&hidden), 4)
            .len(),
        4
    );

    let mut dspark = DSparkStrategy::with_dims(4, 32, 256);
    assert_eq!(
        dspark
            .generate_draft_with_hidden(&[1, 2], Some(&hidden), 4)
            .len(),
        4
    );

    let mut dflash = DFlashStrategy::with_dims(4, 32, 256);
    assert_eq!(
        dflash
            .generate_draft_with_hidden(&[1, 2], Some(&hidden), 4)
            .len(),
        4
    );

    // Dynamic acceptance tracking auto-disables below 20% after >= 10 rounds
    for _ in 0..10 {
        eagle.observe_accepted(4, 0);
    }
    assert!(!eagle.is_enabled());
    assert!(eagle.average_acceptance_rate() < 0.20);
    assert!(eagle.generate_draft(&[1, 2], 4).is_empty());
}

#[test]
fn test_execution_engine_speculative_e2e_and_hybrid_kv_blocks() {
    let dir = fixtures_root().join("qwen3_next");
    let mut engine = ExecutionEngine::from_model_dir(&dir).unwrap();
    engine.set_speculative_strategy(Box::new(Eagle2Strategy::with_dims(4, 64, 256)));
    engine.set_speculative_gamma(4);

    let mut history = vec![1, 2, 3, 4];
    let greedy = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };

    let emitted = engine.step_speculative(&mut history, &greedy).unwrap();
    assert!(!emitted.is_empty());
    assert_eq!(history.len(), 4 + emitted.len());

    // Qwen3-Next has 3 GatedDeltaNet layers (0..3) and 1 SDPA layer (3)
    assert!(engine.kv_cache().blocks_for_layer(0, 0).is_none());
    assert!(engine.kv_cache().blocks_for_layer(0, 1).is_none());
    assert!(engine.kv_cache().blocks_for_layer(0, 2).is_none());
    let attn_blocks = engine.kv_cache().blocks_for_layer(0, 3).unwrap();
    assert_eq!(attn_blocks.len(), 4);
}

#[test]
fn test_eagle3_multilayer_and_hybrid_moe_offload() {
    use air_engine::{Eagle3Strategy, ExpertTier, HybridMoePlacement};
    let mut e3 = Eagle3Strategy::with_dims(4, 32, 256);
    let low = vec![0.1f32; 32];
    let mid = vec![0.2f32; 32];
    let high = vec![0.3f32; 32];
    let drafts = e3.draft_from_multilayer(&[1, 2, 3], &low, &mid, &high, 4);
    assert_eq!(drafts.len(), 4);
    for _ in 0..10 {
        e3.observe_accepted(4, 0);
    }
    assert!(!e3.is_enabled());
    assert!(e3.generate_draft(&[1, 2], 4).is_empty());

    // KTransformers-style placement: 8 experts, 100 MB each, 250 MB VRAM budget -> top 2 hot on GPU
    let counts = [10u64, 500, 3, 420, 1, 7, 25, 2];
    let placement = HybridMoePlacement::from_routing_counts(&counts, 100_000_000, 250_000_000);
    assert_eq!(placement.tier(1), ExpertTier::GpuVram);
    assert_eq!(placement.tier(3), ExpertTier::GpuVram);
    assert_eq!(placement.tier(0), ExpertTier::CpuRamCoCompute);
    // Token activates hot expert 1 + cold expert 0 -> saves 100 MB PCIe drag
    assert_eq!(placement.pcie_bytes_saved(&[1, 0]), 100_000_000);

    let x = vec![1.0f32; 64];
    let w: Vec<f32> = (0..64 * 8).map(|i| (i as f32) * 0.001).collect();
    let y = HybridMoePlacement::eval_cold_expert_linear(&x, &w, 64, 8);
    assert_eq!(y.len(), 8);
    let ref_row0: f32 = (0..64).map(|k| x[k] * w[k]).sum();
    assert!((y[0] - ref_row0).abs() < 1e-4);
}

#[test]
fn test_multi_lora_pool_delta_math_and_engine_integration() {
    // Exact x @ A @ B * (alpha / rank) check
    // x = [[1, 2]], A = [[1, 0], [0, 1]] (2x2), B = [[2, 1], [0, 3]] (2x2), alpha = 4, rank = 2 -> scale = 2
    // x @ A = [1, 2]; (x @ A) @ B = [2, 7]; * 2 = [4, 14]
    let lin = LoraLinear::new(
        2,
        2,
        2,
        4.0,
        vec![1.0, 0.0, 0.0, 1.0],
        vec![2.0, 1.0, 0.0, 3.0],
    )
    .unwrap();
    let delta = lin.forward_delta(&[1.0, 2.0], 1).unwrap();
    assert!((delta[0] - 4.0).abs() < 1e-6);
    assert!((delta[1] - 14.0).abs() < 1e-6);

    // Heterogeneous batch grouping via MultiLoraPool
    let mut a1 = LoraAdapter::new("adapter_a", 2, 4.0);
    a1.add_module("proj", lin.clone());
    let lin_b = LoraLinear::new(2, 2, 1, 1.0, vec![1.0, 1.0], vec![1.0, -1.0]).unwrap();
    let mut a2 = LoraAdapter::new("adapter_b", 1, 1.0);
    a2.add_module("proj", lin_b);

    let mut pool = MultiLoraPool::new(4);
    pool.load_adapter(a1);
    pool.load_adapter(a2);

    let assignments = vec![
        Some(AdapterId::new("adapter_a")),
        None,
        Some(AdapterId::new("adapter_b")),
        Some(AdapterId::new("adapter_a")),
    ];
    let groups = MultiLoraPool::group_by_adapter(&assignments);
    assert_eq!(groups.len(), 3);
    assert_eq!(groups[0].1, vec![0, 3]);

    let x = vec![
        1.0, 2.0, // row 0 -> adapter_a -> [4, 14]
        5.0, 6.0, // row 1 -> none -> [0, 0]
        2.0, 3.0, // row 2 -> adapter_b -> [5, -5]
        0.0, 1.0, // row 3 -> adapter_a -> [0, 6]
    ];
    let mut out = vec![1.0_f32; 8];
    pool.apply_batched_delta("proj", &x, &mut out, 4, 2, 2, &assignments)
        .unwrap();
    assert!((out[0] - 5.0).abs() < 1e-6);
    assert!((out[1] - 15.0).abs() < 1e-6);
    assert!((out[2] - 1.0).abs() < 1e-6);
    assert!((out[4] - 6.0).abs() < 1e-6);
    assert!((out[5] - (-4.0)).abs() < 1e-6);
    assert!((out[6] - 1.0).abs() < 1e-6);
    assert!((out[7] - 7.0).abs() < 1e-6);

    // LRU AdapterCache eviction
    let mut cache = AdapterCache::new(2);
    cache.insert(LoraAdapter::new("a", 1, 1.0));
    cache.insert(LoraAdapter::new("b", 1, 1.0));
    let _ = cache.get(&AdapterId::new("a")); // touch "a", so "b" is LRU
    cache.insert(LoraAdapter::new("c", 1, 1.0));
    assert!(cache.contains(&AdapterId::new("a")));
    assert!(!cache.contains(&AdapterId::new("b")));
    assert!(cache.contains(&AdapterId::new("c")));

    // Wire LoRA into ExecutionEngine::forward_logits
    let dir = fixtures_root().join("llama");
    let mut engine = ExecutionEngine::from_model_dir(&dir).unwrap();
    let base_logits = engine.forward_logits(&[1, 2]).unwrap();

    let h = engine.forward_engine().config.hidden_size;
    let v = engine.forward_engine().config.vocab_size;
    let lm_lora = LoraLinear::new(h, v, 2, 4.0, vec![0.1; h * 2], vec![0.2; 2 * v]).unwrap();
    let mut adapter = LoraAdapter::new("boost", 2, 4.0);
    adapter.add_module("lm_head", lm_lora);
    engine.load_lora_adapter(adapter);
    engine
        .set_active_lora(Some(AdapterId::new("boost")))
        .unwrap();

    let adapted_logits = engine.forward_logits(&[1, 2]).unwrap();
    let diff = base_logits
        .iter()
        .zip(adapted_logits.iter())
        .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(diff > 1e-4, "expected active LoRA to alter logits");
}

#[test]
fn test_eval_perplexity_finite_positive() {
    let dir = fixtures_root().join("llama");
    let mut engine = ExecutionEngine::from_model_dir(&dir).unwrap();
    let tokens = load_input_ids(&dir.join("input_ids.json"));
    let ppl = engine.eval_perplexity(&[tokens]).unwrap();
    assert!(ppl.is_finite() && ppl > 1.0, "unexpected perplexity: {ppl}");
}

#[test]
fn test_decode_executor_hybrid_kv_and_real_forward() {
    let dir = fixtures_root().join("qwen3_next");
    if let Ok(mut exec) = DecodeExecutor::from_model_dir(&dir, 4 * 1024 * 1024) {
        unsafe { exec.capture_for_engine() }.expect("capture_for_engine");
        let tok = exec.decode_token(1).unwrap();
        assert!((tok as usize) < 256);
        assert_eq!(
            exec.last_gpu_hidden().len(),
            exec.forward_engine().config.hidden_size
        );
        assert!(exec.last_gpu_hidden().iter().all(|v| v.is_finite()));
        assert!(exec.blocks_for_layer(0, 0).is_none());
        assert!(exec.blocks_for_layer(0, 3).is_some());
    }
}

#[test]
fn test_g2_golden_latest_7_architectures_via_execution_engine() {
    let root = fixtures_root();
    let latest_archs = [
        "bonsai25", "inkling2", "gemma4", "llama4", "gpt_oss", "glm5", "lfm2",
    ];

    for arch in latest_archs {
        let dir = root.join(arch);
        let engine = ExecutionEngine::from_model_dir(&dir)
            .unwrap_or_else(|e| panic!("failed to load {arch}: {e}"));
        let tokens = load_input_ids(&dir.join("input_ids.json"));
        let ref_logits = load_ref_logits_bin(&dir.join("ref_logits.bin"));

        let actual = engine.forward_logits(&tokens).unwrap();
        assert_eq!(
            actual.len(),
            ref_logits.len(),
            "{arch} logit length mismatch"
        );
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "{arch} produced non-finite logits"
        );

        let max_ref = ref_logits.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let max_abs = actual
            .iter()
            .zip(ref_logits.iter())
            .fold(0.0_f32, |m, (&a, &r)| m.max((a - r).abs()));
        let max_rel = max_abs / max_ref.max(1e-5);

        assert!(
            max_abs < 2e-2 && max_rel < 5e-3,
            "{arch} failed G2: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}"
        );
    }

    let greedy = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };

    // 1) Verify bonsai25 MTP heads (step_speculative)
    let mut bonsai = ExecutionEngine::from_model_dir(root.join("bonsai25")).unwrap();
    assert_eq!(bonsai.speculative_strategy().name(), "MTP");
    let mut bonsai_hist = vec![1, 2, 3, 4];
    let emitted = bonsai.step_speculative(&mut bonsai_hist, &greedy).unwrap();
    assert!(!emitted.is_empty());
    assert_eq!(bonsai_hist.len(), 4 + emitted.len());
    assert!(bonsai_hist.iter().all(|&t| (t as usize) < 256));

    // 2) Verify inkling2 looped PagedKvCache block counts (1 + 2*2 + 1 = 6 expanded layers)
    let mut inkling = ExecutionEngine::from_model_dir(root.join("inkling2")).unwrap();
    assert_eq!(inkling.kv_cache().num_layers(), 6);
    inkling.speculative_kv_pre_write(&[1, 2]);
    assert_eq!(inkling.kv_cache().used_block_count(), 12);
    for l in 0..6 {
        assert_eq!(
            inkling.kv_cache().blocks_for_layer(0, l).unwrap().len(),
            2,
            "inkling2 layer {l} block count mismatch"
        );
    }

    // 3) Verify gemma4 KV-shared tail skip (layers 0,1 allocate; layer 2 returns None)
    let mut gemma4 = ExecutionEngine::from_model_dir(root.join("gemma4")).unwrap();
    assert_eq!(gemma4.kv_cache().num_layers(), 3);
    gemma4.speculative_kv_pre_write(&[1]);
    assert_eq!(gemma4.kv_cache().used_block_count(), 2);
    assert_eq!(gemma4.kv_cache().blocks_for_layer(0, 0).unwrap().len(), 1);
    assert_eq!(gemma4.kv_cache().blocks_for_layer(0, 1).unwrap().len(), 1);
    assert!(gemma4.kv_cache().blocks_for_layer(0, 2).is_none());

    // 4) Verify lfm2 ShortConv layer 0 allocates 0 KV blocks while layer 1 allocates 1
    let mut lfm2 = ExecutionEngine::from_model_dir(root.join("lfm2")).unwrap();
    lfm2.speculative_kv_pre_write(&[1]);
    assert!(lfm2.kv_cache().blocks_for_layer(0, 0).is_none());
    assert_eq!(lfm2.kv_cache().blocks_for_layer(0, 1).unwrap().len(), 1);
}

#[test]
fn test_gguf_latest_models_q1_0_ptq1_0_mxfp4_and_moe_e2e() {
    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn push_str(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str) {
        write_gguf_str(kv, k);
        kv.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(kv, v);
        *cnt += 1;
    }
    fn push_u32(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32) {
        write_gguf_str(kv, k);
        kv.extend_from_slice(&4u32.to_le_bytes());
        kv.extend_from_slice(&v.to_le_bytes());
        *cnt += 1;
    }
    fn write_gguf_file(
        path: &std::path::Path,
        kv_count: u64,
        kv: &[u8],
        tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
    ) {
        let mut tensor_infos = Vec::new();
        let mut payload = Vec::new();
        for (name, dims, dtype_id, data) in tensors {
            while payload.len() % 32 != 0 {
                payload.push(0);
            }
            let offset = payload.len() as u64;
            payload.extend_from_slice(data);
            write_gguf_str(&mut tensor_infos, name);
            tensor_infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                tensor_infos.extend_from_slice(&d.to_le_bytes());
            }
            tensor_infos.extend_from_slice(&dtype_id.to_le_bytes());
            tensor_infos.extend_from_slice(&offset.to_le_bytes());
        }
        let mut gguf = Vec::new();
        gguf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&kv_count.to_le_bytes());
        gguf.extend_from_slice(kv);
        gguf.extend_from_slice(&tensor_infos);
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&payload);
        std::fs::write(path, gguf).unwrap();
    }

    let dir = std::env::temp_dir().join(format!(
        "air_engine_gguf_latest_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let f32_bytes =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let pattern_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len).map(|i| (((i % 7) as f32) - 3.0) * scale).collect()
    };
    let q1_0_mat = |rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        SubBitQuantizer::quantize_q1_0_g128(&pattern_vec(rows * cols, scale))
    };
    let ptq1_0_mat = |rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        SubBitQuantizer::quantize_ptq1_0(&pattern_vec(rows * cols, scale))
    };
    let mxfp4_mat = |rows: usize, cols: usize| -> Vec<u8> {
        let blocks = (rows * cols) / 32;
        let mut blk = [0x11u8; 17];
        blk[0] = 127; // 2^0 * 0.5 = 0.5
        let mut out = Vec::with_capacity(blocks * 17);
        for _ in 0..blocks {
            out.extend_from_slice(&blk);
        }
        out
    };

    let ones64 = f32_bytes(&[1.0_f32; 64]);
    let zeros64 = f32_bytes(&[0.0_f32; 64]);
    let zeros16 = f32_bytes(&[0.0_f32; 16]);
    let emb_bytes = f32_bytes(&pattern_vec(16 * 64, 0.08));
    let head_bytes = f32_bytes(&pattern_vec(16 * 64, 0.06));
    let greedy = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };

    // 1) Bonsai (Q1_0_g128 + PTQ1_0 + GDN + SDPA + MTP)
    let bonsai_path = dir.join("bonsai_q1_ptq1.gguf");
    let mut kv1 = Vec::new();
    let mut cnt1 = 0u64;
    push_str(&mut kv1, &mut cnt1, "general.architecture", "bonsai");
    push_u32(&mut kv1, &mut cnt1, "bonsai.vocab_size", 16);
    push_u32(&mut kv1, &mut cnt1, "bonsai.embedding_length", 64);
    push_u32(&mut kv1, &mut cnt1, "bonsai.block_count", 2);
    push_u32(&mut kv1, &mut cnt1, "bonsai.attention.head_count", 4);
    push_u32(&mut kv1, &mut cnt1, "bonsai.attention.head_count_kv", 2);
    push_u32(&mut kv1, &mut cnt1, "bonsai.attention.key_length", 16);
    push_u32(&mut kv1, &mut cnt1, "bonsai.feed_forward_length", 128);
    push_u32(&mut kv1, &mut cnt1, "bonsai.full_attention_interval", 2);
    push_u32(&mut kv1, &mut cnt1, "bonsai.rope.dimension_count", 8);
    push_u32(&mut kv1, &mut cnt1, "bonsai.ssm.group_count", 2);
    push_u32(&mut kv1, &mut cnt1, "bonsai.ssm.time_step_rank", 4);
    push_u32(&mut kv1, &mut cnt1, "bonsai.ssm.state_size", 16);
    push_u32(&mut kv1, &mut cnt1, "bonsai.attention.value_length", 16);
    push_u32(&mut kv1, &mut cnt1, "bonsai.nextn_predict_layers", 1);

    let bonsai_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        ("token_embd.weight", vec![64, 16], 0, emb_bytes.clone()),
        ("blk.0.attn_norm.weight", vec![64], 0, zeros64.clone()),
        (
            "blk.0.linear_attn_q.weight",
            vec![64, 32],
            41,
            q1_0_mat(32, 64, 0.04),
        ),
        (
            "blk.0.linear_attn_k.weight",
            vec![64, 32],
            41,
            q1_0_mat(32, 64, 0.04),
        ),
        (
            "blk.0.linear_attn_v.weight",
            vec![64, 64],
            41,
            q1_0_mat(64, 64, 0.04),
        ),
        (
            "blk.0.linear_attn_a.weight",
            vec![64, 4],
            41,
            q1_0_mat(4, 64, 0.04),
        ),
        (
            "blk.0.linear_attn_b.weight",
            vec![64, 4],
            41,
            q1_0_mat(4, 64, 0.04),
        ),
        (
            "blk.0.linear_attn_g.weight",
            vec![64, 64],
            41,
            q1_0_mat(64, 64, 0.04),
        ),
        ("blk.0.linear_attn_A_log", vec![4], 0, f32_bytes(&[-0.5; 4])),
        (
            "blk.0.linear_attn_dt_bias",
            vec![4],
            0,
            f32_bytes(&[0.05; 4]),
        ),
        (
            "blk.0.linear_attn_norm.weight",
            vec![16],
            0,
            zeros16.clone(),
        ),
        (
            "blk.0.linear_attn_out.weight",
            vec![64, 64],
            41,
            q1_0_mat(64, 64, 0.04),
        ),
        ("blk.0.ffn_norm.weight", vec![64], 0, zeros64.clone()),
        (
            "blk.0.ffn_gate.weight",
            vec![64, 128],
            143,
            ptq1_0_mat(128, 64, 0.04),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![64, 128],
            143,
            ptq1_0_mat(128, 64, 0.04),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![128, 64],
            143,
            ptq1_0_mat(64, 128, 0.04),
        ),
        ("blk.1.attn_norm.weight", vec![64], 0, zeros64.clone()),
        (
            "blk.1.attn_q.weight",
            vec![64, 64],
            41,
            q1_0_mat(64, 64, 0.04),
        ),
        (
            "blk.1.attn_k.weight",
            vec![64, 32],
            41,
            q1_0_mat(32, 64, 0.04),
        ),
        (
            "blk.1.attn_v.weight",
            vec![64, 32],
            41,
            q1_0_mat(32, 64, 0.04),
        ),
        (
            "blk.1.attn_gate.weight",
            vec![64, 64],
            41,
            q1_0_mat(64, 64, 0.04),
        ),
        (
            "blk.1.attn_output.weight",
            vec![64, 64],
            41,
            q1_0_mat(64, 64, 0.04),
        ),
        ("blk.1.attn_q_norm.weight", vec![16], 0, zeros16.clone()),
        ("blk.1.attn_k_norm.weight", vec![16], 0, zeros16.clone()),
        ("blk.1.ffn_norm.weight", vec![64], 0, zeros64.clone()),
        (
            "blk.1.ffn_gate.weight",
            vec![64, 128],
            143,
            ptq1_0_mat(128, 64, 0.04),
        ),
        (
            "blk.1.ffn_up.weight",
            vec![64, 128],
            143,
            ptq1_0_mat(128, 64, 0.04),
        ),
        (
            "blk.1.ffn_down.weight",
            vec![128, 64],
            143,
            ptq1_0_mat(64, 128, 0.04),
        ),
        ("output_norm.weight", vec![64], 0, zeros64.clone()),
        ("output.weight", vec![64, 16], 0, head_bytes.clone()),
        ("nextn.0.enorm.weight", vec![64], 0, zeros64.clone()),
        ("nextn.0.hnorm.weight", vec![64], 0, zeros64.clone()),
        (
            "nextn.0.eh_proj.weight",
            vec![128, 64],
            41,
            q1_0_mat(64, 128, 0.04),
        ),
        (
            "nextn.0.shared_head_norm.weight",
            vec![64],
            0,
            zeros64.clone(),
        ),
        (
            "nextn.0.shared_head.weight",
            vec![64, 16],
            0,
            head_bytes.clone(),
        ),
    ];
    write_gguf_file(&bonsai_path, cnt1, &kv1, &bonsai_tensors);

    let mut bonsai_eng = ExecutionEngine::from_gguf(&bonsai_path).unwrap();
    assert!(bonsai_eng
        .forward_engine()
        .config
        .spec
        .flags
        .contains(Flags::MTP_HEADS));
    let mut hist1 = vec![1, 2, 3];
    let tok1 = bonsai_eng.step(&mut hist1, &greedy).unwrap();
    assert!((tok1 as usize) < 16);
    assert_eq!(hist1.len(), 4);

    // 2) Qwen3-MoE (MXFP4 + QK-norm + MoeTopK)
    let moe_path = dir.join("qwen3moe_mxfp4.gguf");
    let mut kv2 = Vec::new();
    let mut cnt2 = 0u64;
    push_str(&mut kv2, &mut cnt2, "general.architecture", "qwen3moe");
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.vocab_size", 16);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.embedding_length", 64);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.block_count", 1);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.attention.head_count", 4);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.attention.head_count_kv", 2);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.attention.key_length", 16);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.feed_forward_length", 64);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.expert_count", 4);
    push_u32(&mut kv2, &mut cnt2, "qwen3moe.expert_used_count", 2);
    push_u32(
        &mut kv2,
        &mut cnt2,
        "qwen3moe.expert_feed_forward_length",
        64,
    );

    let mut moe_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        ("token_embd.weight", vec![64, 16], 0, emb_bytes.clone()),
        ("blk.0.attn_norm.weight", vec![64], 0, ones64.clone()),
        ("blk.0.attn_q.weight", vec![64, 64], 39, mxfp4_mat(64, 64)),
        ("blk.0.attn_k.weight", vec![64, 32], 39, mxfp4_mat(32, 64)),
        ("blk.0.attn_v.weight", vec![64, 32], 39, mxfp4_mat(32, 64)),
        (
            "blk.0.attn_output.weight",
            vec![64, 64],
            39,
            mxfp4_mat(64, 64),
        ),
        (
            "blk.0.attn_q_norm.weight",
            vec![16],
            0,
            f32_bytes(&[1.0; 16]),
        ),
        (
            "blk.0.attn_k_norm.weight",
            vec![16],
            0,
            f32_bytes(&[1.0; 16]),
        ),
        ("blk.0.ffn_norm.weight", vec![64], 0, ones64.clone()),
        (
            "blk.0.ffn_gate_inp.weight",
            vec![64, 4],
            0,
            f32_bytes(&pattern_vec(4 * 64, 0.05)),
        ),
        ("output_norm.weight", vec![64], 0, ones64.clone()),
        ("output.weight", vec![64, 16], 0, head_bytes.clone()),
    ];
    let exp_names: Vec<String> = (0..4)
        .flat_map(|e| {
            [
                format!("blk.0.ffn_gate.{e}.weight"),
                format!("blk.0.ffn_up.{e}.weight"),
                format!("blk.0.ffn_down.{e}.weight"),
            ]
        })
        .collect();
    for ename in &exp_names {
        moe_tensors.push((ename.as_str(), vec![64, 64], 39, mxfp4_mat(64, 64)));
    }
    write_gguf_file(&moe_path, cnt2, &kv2, &moe_tensors);

    let mut moe_eng = ExecutionEngine::from_gguf(&moe_path).unwrap();
    assert!(moe_eng
        .forward_engine()
        .config
        .spec
        .flags
        .contains(Flags::QK_NORM));
    assert!(matches!(
        moe_eng.forward_engine().config.spec.ffn,
        Ffn::MoeTopK {
            n_experts: 4,
            k: 2,
            ..
        }
    ));
    let mut hist2 = vec![1, 2, 3];
    let tok2 = moe_eng.step(&mut hist2, &greedy).unwrap();
    assert!((tok2 as usize) < 16);
    assert_eq!(hist2.len(), 4);

    // 3) LFM2 (ShortConv + MXFP4)
    let lfm_path = dir.join("lfm2_shortconv_mxfp4.gguf");
    let mut kv3 = Vec::new();
    let mut cnt3 = 0u64;
    push_str(&mut kv3, &mut cnt3, "general.architecture", "lfm2");
    push_u32(&mut kv3, &mut cnt3, "lfm2.vocab_size", 16);
    push_u32(&mut kv3, &mut cnt3, "lfm2.embedding_length", 64);
    push_u32(&mut kv3, &mut cnt3, "lfm2.block_count", 1);
    push_u32(&mut kv3, &mut cnt3, "lfm2.attention.head_count", 4);
    push_u32(&mut kv3, &mut cnt3, "lfm2.attention.head_count_kv", 2);
    push_u32(&mut kv3, &mut cnt3, "lfm2.attention.key_length", 16);
    push_u32(&mut kv3, &mut cnt3, "lfm2.feed_forward_length", 128);
    push_u32(&mut kv3, &mut cnt3, "lfm2.ssm.conv_kernel", 2);

    let lfm_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        ("token_embd.weight", vec![64, 16], 0, emb_bytes),
        ("blk.0.attn_norm.weight", vec![64], 0, ones64.clone()),
        (
            "blk.0.shortconv_in.weight",
            vec![64, 192],
            39,
            mxfp4_mat(192, 64),
        ),
        (
            "blk.0.shortconv.weight",
            vec![2, 1, 64],
            0,
            f32_bytes(&pattern_vec(64 * 2, 0.2)),
        ),
        (
            "blk.0.shortconv_out.weight",
            vec![64, 64],
            39,
            mxfp4_mat(64, 64),
        ),
        ("blk.0.ffn_norm.weight", vec![64], 0, ones64.clone()),
        (
            "blk.0.ffn_gate.weight",
            vec![64, 128],
            39,
            mxfp4_mat(128, 64),
        ),
        ("blk.0.ffn_up.weight", vec![64, 128], 39, mxfp4_mat(128, 64)),
        (
            "blk.0.ffn_down.weight",
            vec![128, 64],
            39,
            mxfp4_mat(64, 128),
        ),
        ("output_norm.weight", vec![64], 0, ones64),
        ("output.weight", vec![64, 16], 0, head_bytes),
    ];
    write_gguf_file(&lfm_path, cnt3, &kv3, &lfm_tensors);

    let mut lfm_eng = ExecutionEngine::from_gguf(&lfm_path).unwrap();
    assert_eq!(
        lfm_eng.forward_engine().config.spec.mixer,
        Mixer::ShortConv { kernel: 2 }
    );
    assert!(lfm_eng.kv_cache().blocks_for_layer(0, 0).is_none());
    let mut hist3 = vec![1, 2, 3];
    let tok3 = lfm_eng.step(&mut hist3, &greedy).unwrap();
    assert!((tok3 as usize) < 16);
    assert_eq!(hist3.len(), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

fn write_f32_safetensors(path: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::<u8>::new();
    for (name, shape, vals) in tensors {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let h_bytes = serde_json::to_vec(&header).unwrap();
    let mut buf = Vec::with_capacity(8 + h_bytes.len() + data.len());
    buf.extend_from_slice(&(h_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&h_bytes);
    buf.extend_from_slice(&data);
    std::fs::write(path, buf).unwrap();
}

#[test]
fn test_dflash2_two_tap_conv_and_pairwise_path_selector() {
    use air_engine::speculative::DFlash2Strategy;
    let h = 8usize;
    let v = 16usize;
    let g = 8usize;
    let r = 4usize;
    let mut d2 = DFlash2Strategy::with_dims(4, h, v, 3);
    assert!(!d2.has_real_weights());
    assert_eq!(d2.name(), "DFlash2");

    // Two-tap dynamic conv blends slot 0 with anchor and slot 1 with slot 0
    let anchor = vec![10.0f32; h];
    let slots = vec![vec![0.0f32; h], vec![4.0f32; h]];
    let zero_gates = vec![0.0f32; 2 * g * h]; // softmax([0,0]) = [0.5, 0.5]
    let mixed = d2.apply_two_tap_dynamic_conv(&slots, &anchor, &zero_gates);
    assert!(
        (mixed[0][0] - 5.0).abs() < 1e-5,
        "slot 0 must average anchor and cur"
    );
    assert!(
        (mixed[1][0] - 2.0).abs() < 1e-5,
        "slot 1 must average slot 0 and cur"
    );

    // Pairwise Viterbi DP picks coherent path (2 -> 3) over greedy (0 -> 1)
    let mut embed = vec![0.0f32; v * h];
    embed[2 * h] = 10.0;
    embed[3 * h] = 10.0;
    let mut pair_l = vec![0.0f32; r * h];
    let mut pair_r = vec![0.0f32; r * h];
    pair_l[0] = 1.0;
    pair_r[0] = 1.0;
    d2.set_weights(
        h,
        v,
        g,
        r,
        vec![0.0; h * h],
        vec![0.0; h * h],
        vec![0.0; 4 * h],
        zero_gates.clone(),
        zero_gates,
        pair_l,
        pair_r,
        vec![0.0; v * h],
        embed,
    );
    assert!(d2.has_real_weights());
    let mut l0 = vec![-10.0f32; v];
    l0[0] = 5.0; // greedy winner
    l0[2] = 4.9; // strongly compatible with token 3
    let mut l1 = vec![-10.0f32; v];
    l1[1] = 5.0; // greedy winner
    l1[3] = 4.9; // strongly compatible with token 2
    let path = d2.select_pairwise_path(&[l0, l1]);
    assert_eq!(
        path,
        vec![2, 3],
        "pairwise DP must pick coherent pair over greedy"
    );

    let draft = d2.generate_draft(&[1, 2, 3], 4);
    assert_eq!(draft.len(), 4);
}

#[test]
fn test_all_drafters_load_real_safetensors_checkpoints() {
    use air_engine::speculative::{DFlash2Strategy, Eagle3Strategy, SpeculativeStrategy};
    let h = 8usize;
    let v = 16usize;
    let r = 4usize;
    let g = 8usize;
    let dir = std::env::temp_dir().join(format!("air_spec_ckpt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let st_path = dir.join("draft.safetensors");
    write_f32_safetensors(
        &st_path,
        &[
            ("dflash2.mix_proj.weight", vec![h, h], vec![0.05; h * h]),
            ("dflash2.mlp_proj.weight", vec![h, h], vec![0.05; h * h]),
            ("dflash2.lm_head.weight", vec![v, h], vec![0.1; v * h]),
            ("dflash2.embed_tokens.weight", vec![v, h], vec![0.1; v * h]),
            ("dflash2.pos_embed.weight", vec![4, h], vec![0.02; 4 * h]),
            (
                "dflash2.conv_mix_gate.weight",
                vec![2 * g, h],
                vec![0.0; 2 * g * h],
            ),
            (
                "dflash2.conv_mlp_gate.weight",
                vec![2 * g, h],
                vec![0.0; 2 * g * h],
            ),
            ("dflash2.pair_left.weight", vec![r, h], vec![0.2; r * h]),
            ("dflash2.pair_right.weight", vec![r, h], vec![0.2; r * h]),
            ("dflash.block_proj.weight", vec![h, h], vec![0.05; h * h]),
            ("dflash.lm_head.weight", vec![v, h], vec![0.1; v * h]),
            ("eagle.proj.weight", vec![h, h], vec![0.05; h * h]),
            ("eagle.lm_head.weight", vec![v, h], vec![0.1; v * h]),
            ("eagle3.fc.weight", vec![h, h * 3], vec![0.05; h * h * 3]),
            ("eagle3.lm_head.weight", vec![v, h], vec![0.1; v * h]),
            (
                "mtp.layers.0.eh_proj.weight",
                vec![h, h * 2],
                vec![0.05; h * h * 2],
            ),
            ("dspark.down_proj.weight", vec![2, h], vec![0.05; 2 * h]),
            ("dspark.up_proj.weight", vec![h, 2], vec![0.05; h * 2]),
            ("dspark.lm_head.weight", vec![v, h], vec![0.1; v * h]),
            ("medusa.heads.0.weight", vec![h, h], vec![0.05; h * h]),
            ("medusa.lm_head.weight", vec![v, h], vec![0.1; v * h]),
            ("lm_head.weight", vec![v, h], vec![0.1; v * h]),
            ("embed_tokens.weight", vec![v, h], vec![0.1; v * h]),
        ],
    );

    let mut strategies: Vec<Box<dyn SpeculativeStrategy>> = vec![
        Box::new(DFlash2Strategy::with_dims(4, h, v, 3)),
        Box::new(DFlashStrategy::with_dims(4, h, v)),
        Box::new(Eagle2Strategy::with_dims(4, h, v)),
        Box::new(Eagle3Strategy::with_dims(4, h, v)),
        Box::new(MtpStrategy::with_dims(2, h, v)),
        Box::new(DSparkStrategy::with_dims(4, h, v)),
        Box::new(MedusaStrategy::with_dims(2, h, v)),
    ];
    for s in &mut strategies {
        assert!(!s.has_real_weights(), "{} should start synthetic", s.name());
        assert!(
            s.load_checkpoint(&st_path).unwrap(),
            "{} failed to load",
            s.name()
        );
        assert!(
            s.has_real_weights(),
            "{} should report real weights",
            s.name()
        );
        let d = s.generate_draft(&[1, 2, 3], 2);
        assert!(!d.is_empty(), "{} produced empty draft", s.name());
    }

    // Training-free strategies report real weights = true and Jacobi window works
    let ng = NgramStrategy::new(3);
    assert!(ng.has_real_weights());
    let mut lh = LookaheadStrategy::new(4, 8);
    assert!(lh.has_real_weights());
    lh.record_jacobi_window(10, &[11, 12], &[11, 13, 14]);
    assert!(lh.pool_len() >= 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_runtime_placement_policy_gdn_cache_and_live_expert_trace() {
    use air_core::ops::packed_store::PackedWeightStore;
    use air_core::types::DType;
    use air_engine::placement::{plan_placement, HardwareBudget, HardwareTier};
    use std::sync::Arc;

    // 1. Real hybrid GDN+SDPA fixture (qwen3_next, hidden_size=64 % 32 == 0).
    let qwen_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen3_next");
    let mut eng = ExecutionEngine::from_model_dir(&qwen_dir).unwrap();
    eng.set_speculative_strategy(Box::new(NgramStrategy::new(3)));

    let hw = HardwareBudget::default();
    let mut plan = plan_placement(
        "qwen3_next",
        &eng.forward_engine().config,
        &hw,
        128,
        4.5,
        0,
        0,
        0,
    );
    // Force LM head to GPU VRAM first.
    if let Some(c) = plan.components.iter_mut().find(|c| {
        c.component.to_ascii_lowercase().contains("lm head")
            || c.component.to_ascii_lowercase().contains("embedding")
    }) {
        c.tier = HardwareTier::GpuVram;
    }
    eng.set_placement_plan(Some(plan.clone()));

    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut hist = vec![1u32, 3, 5];
    eng.step(&mut hist, &params).unwrap();
    eng.step(&mut hist, &params).unwrap();

    let s_gpu = eng.runtime_stats();
    assert!(
        s_gpu.gdn_cache_hits > 0,
        "expected GDN persistent cache hits"
    );
    assert_eq!(s_gpu.lm_head_tier, Some(HardwareTier::GpuVram));
    let gpu_calls_before = s_gpu.gpu_q4_matvecs;
    let cpu_calls_before = s_gpu.cpu_f32_matvecs;
    assert!(
        gpu_calls_before + cpu_calls_before >= 1,
        "expected at least one lm_head matvec under GpuVram policy"
    );

    // 2. Override ALL components to CPU SIMD -> runtime MUST stop dispatching GPU Q4 across all layers.
    for c in &mut plan.components {
        c.tier = HardwareTier::CpuSimd;
    }
    eng.set_placement_plan(Some(plan));
    eng.step(&mut hist, &params).unwrap();
    let s_cpu = eng.runtime_stats();
    assert_eq!(s_cpu.lm_head_tier, Some(HardwareTier::CpuSimd));
    assert_eq!(
        s_cpu.gpu_q4_matvecs, gpu_calls_before,
        "CpuSimd override must not dispatch GPU Q4 matvec"
    );
    assert!(
        s_cpu.cpu_f32_matvecs > cpu_calls_before || s_cpu.cpu_packed_matvecs > 0,
        "CpuSimd override must dispatch CPU matvec"
    );

    // 3. PackedWeightStore (Q4_0) executes zero-copy packed matvec when attached.
    let vocab = eng.forward_engine().config.vocab_size;
    let h = eng.forward_engine().config.hidden_size;
    let raw_q4 = vec![0x00u8; vocab * (h / 32) * 18];
    let mut store = PackedWeightStore::new();
    store.insert_owned("lm_head.weight", DType::Q4_0, vec![vocab, h], &raw_q4);
    eng.set_packed_store(Some(Arc::new(store)));
    let _ = eng.project_logits_with_policy(&vec![0.1f32; h]).unwrap();
    assert_eq!(
        eng.runtime_stats().cpu_packed_matvecs,
        1,
        "expected packed Q4_0 lm_head matvec when PackedWeightStore is attached"
    );

    // 4. Live MoE expert routing trace on real MoE fixture (glm5).
    let moe_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/glm5");
    let mut moe_eng = ExecutionEngine::from_model_dir(&moe_dir).unwrap();
    let moe_plan = plan_placement(
        "glm5",
        &moe_eng.forward_engine().config,
        &hw,
        128,
        4.5,
        0,
        0,
        0,
    );
    moe_eng.set_placement_plan(Some(moe_plan));
    let _ = moe_eng.forward_logits(&[1, 2, 3]).unwrap();
    let ms = moe_eng.runtime_stats();
    assert!(
        ms.live_expert_total_calls > 0,
        "expected live MoE expert routing trace counts"
    );
    assert_eq!(
        ms.live_expert_hits_vram + ms.live_expert_calls_cpu,
        ms.live_expert_total_calls
    );
    println!(
        "RUNTIME_PLACEMENT_PROOF gpu_q4={} cpu_packed={} cpu_f32={} gdn_hits={} moe_calls={} (vram={} cpu={})",
        s_gpu.gpu_q4_matvecs,
        eng.runtime_stats().cpu_packed_matvecs,
        s_cpu.cpu_f32_matvecs,
        s_cpu.gdn_cache_hits,
        ms.live_expert_total_calls,
        ms.live_expert_hits_vram,
        ms.live_expert_calls_cpu
    );
}

#[test]
fn test_zero_copy_mmap_all_layers_and_cuda_q4_dispatch() {
    use air_engine::placement::{plan_placement, HardwareBudget, HardwareTier};

    let dir = std::env::temp_dir().join(format!(
        "air_mmap_all_layers_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("llama_q4_0_2l.gguf");

    let push_str = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str| {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v.as_bytes());
        *cnt += 1;
    };
    let push_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32| {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
        *cnt += 1;
    };
    let q4_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = (rows * cols) / 32;
        let mut out = Vec::with_capacity(blocks * 18);
        for b in 0..blocks {
            let scale = half::f16::from_f32(0.02 + ((b + seed) % 3) as f32 * 0.005);
            out.extend_from_slice(&scale.to_le_bytes());
            for j in 0..16 {
                let lo = ((b * 3 + j * 5 + seed) % 16) as u8;
                let hi = ((b * 7 + j * 2 + seed) % 16) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    };
    let f32_vec = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut kv = Vec::new();
    let mut cnt = 0u64;
    push_str(&mut kv, &mut cnt, "general.architecture", "llama");
    push_u32(&mut kv, &mut cnt, "llama.vocab_size", 32);
    push_u32(&mut kv, &mut cnt, "llama.embedding_length", 64);
    push_u32(&mut kv, &mut cnt, "llama.block_count", 2);
    push_u32(&mut kv, &mut cnt, "llama.attention.head_count", 4);
    push_u32(&mut kv, &mut cnt, "llama.attention.head_count_kv", 2);
    push_u32(&mut kv, &mut cnt, "llama.attention.key_length", 16);
    push_u32(&mut kv, &mut cnt, "llama.feed_forward_length", 128);

    let ones64 = f32_vec(&[1.0f32; 64]);
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            vec![64, 32],
            2,
            q4_mat(32, 64, 1),
        ),
        ("output.weight".into(), vec![64, 32], 2, q4_mat(32, 64, 2)),
        ("output_norm.weight".into(), vec![64], 0, ones64.clone()),
    ];
    for l in 0..2usize {
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![64],
            0,
            ones64.clone(),
        ));
        tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![64],
            0,
            ones64.clone(),
        ));
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![64, 64],
            2,
            q4_mat(64, 64, 10 + l),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![64, 32],
            2,
            q4_mat(32, 64, 20 + l),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![64, 32],
            2,
            q4_mat(32, 64, 30 + l),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![64, 64],
            2,
            q4_mat(64, 64, 40 + l),
        ));
        tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![64, 128],
            2,
            q4_mat(128, 64, 50 + l),
        ));
        tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![64, 128],
            2,
            q4_mat(128, 64, 60 + l),
        ));
        tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![128, 64],
            2,
            q4_mat(64, 128, 70 + l),
        ));
    }

    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    file.extend_from_slice(&3u32.to_le_bytes());
    file.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    file.extend_from_slice(&cnt.to_le_bytes());
    file.extend_from_slice(&kv);

    let mut payload = Vec::new();
    for (name, dims, dtype, data) in &tensors {
        let pad = (32 - (payload.len() % 32)) % 32;
        payload.resize(payload.len() + pad, 0);
        let offset = payload.len() as u64;
        payload.extend_from_slice(data);

        file.extend_from_slice(&(name.len() as u64).to_le_bytes());
        file.extend_from_slice(name.as_bytes());
        file.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            file.extend_from_slice(&d.to_le_bytes());
        }
        file.extend_from_slice(&dtype.to_le_bytes());
        file.extend_from_slice(&offset.to_le_bytes());
    }
    let align_pad = (32 - (file.len() % 32)) % 32;
    file.resize(file.len() + align_pad, 0);
    file.extend_from_slice(&payload);
    std::fs::write(&gguf_path, &file).unwrap();

    // 1. RAM reduction: zero-copy mmap keeps >95% of weights out of eager f32 WeightStore.
    let eager = ExecutionEngine::from_gguf(&gguf_path).unwrap();
    let mut packed = ExecutionEngine::from_gguf_packed(&gguf_path).unwrap();
    let eager_f32 = eager.weight_store_f32_bytes();
    let packed_f32 = packed.weight_store_f32_bytes();
    assert!(
        packed_f32 * 10 < eager_f32,
        "expected >10x less eager f32 RAM: packed={packed_f32} eager={eager_f32}"
    );
    assert!(packed.packed_store_bytes() > 0);

    // 2. Exact numerical parity on uncached forward_logits.
    let toks = [1u32, 3, 5];
    let ref_logits = eager.forward_logits(&toks).unwrap();
    let mmap_logits = packed.forward_logits(&toks).unwrap();
    let max_err = ref_logits
        .iter()
        .zip(mmap_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "mmap vs eager parity max_err={max_err}");

    // 3. All-layer CUDA Q4 dispatch under GpuVram placement.
    packed.set_speculative_strategy(Box::new(NgramStrategy::new(3)));
    let hw = HardwareBudget::default();
    let mut plan = plan_placement(
        "llama_q4_0_2l",
        &packed.forward_engine().config,
        &hw,
        128,
        4.5,
        0,
        0,
        0,
    );
    for c in &mut plan.components {
        c.tier = HardwareTier::GpuVram;
    }
    packed.set_placement_plan(Some(plan.clone()));
    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut hist = vec![1u32, 3, 5];
    packed.step(&mut hist, &params).unwrap(); // prefill (rows=3 -> GPU Q4 prefill!)
    let gpu_after_prefill = packed.runtime_stats().gpu_q4_matvecs;
    packed.step(&mut hist, &params).unwrap(); // decode (rows=1 -> GPU Q4 all 14 layers + lm_head!)
    let s_gpu = packed.runtime_stats();
    let decode_gpu_calls = s_gpu.gpu_q4_matvecs - gpu_after_prefill;
    let has_cuda = air_hal::cuda::kernel_loader::CudaKernelLoader::load_default().is_ok();
    if has_cuda {
        assert!(gpu_after_prefill > 0, "expected GPU Q4 prefill matvecs > 0");
        // Either the fused multi-layer CUDA Graph runs all 2 layers in 1 launch (+1 lm_head GPU Q4),
        // or the per-matvec fallback runs all 14 layer matvecs + lm_head = 15 GPU Q4 launches.
        assert!(
            s_gpu.gpu_graph_replays >= 4 || decode_gpu_calls >= 15,
            "expected multi-layer graph replays (>=4) or all-layer GPU Q4 decode (>=15), got graph={} decode_q4={decode_gpu_calls}",
            s_gpu.gpu_graph_replays
        );
    }

    // 4. Switching ALL components to CpuSimd freezes gpu_q4_matvecs and runs EVERY layer from mmap!
    for c in &mut plan.components {
        c.tier = HardwareTier::CpuSimd;
    }
    packed.set_placement_plan(Some(plan));
    let mmap_before = s_gpu.cpu_packed_matvecs;
    packed.step(&mut hist, &params).unwrap();
    let s_cpu = packed.runtime_stats();
    assert_eq!(s_cpu.gpu_q4_matvecs, s_gpu.gpu_q4_matvecs);
    assert!(
        s_cpu.cpu_packed_matvecs - mmap_before >= 15,
        "expected all-layer + lm_head zero-copy mmap matvecs (>=15), got {}",
        s_cpu.cpu_packed_matvecs - mmap_before
    );
    let prefill_batches = packed.runtime_stats().gpu_q4_prefill_batches;
    println!(
        "ALL_LAYER_MMAP_GPU_PROOF eager_f32={}B packed_f32={}B ({:.1}x smaller) max_err={:.2e} gpu_graph_replays={} gpu_q4_prefill={} prefill_v3_batches={} gpu_q4_decode={} mmap_decode={}",
        eager_f32,
        packed_f32,
        eager_f32 as f64 / packed_f32.max(1) as f64,
        max_err,
        s_gpu.gpu_graph_replays,
        gpu_after_prefill,
        prefill_batches,
        decode_gpu_calls,
        s_cpu.cpu_packed_matvecs - mmap_before
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_3d_fused_moe_gguf_zero_copy_mmap_parity() {
    let dir = std::env::temp_dir().join(format!(
        "air_moe3d_mmap_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("moe3d_q4.gguf");

    let push_str = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str| {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v.as_bytes());
        *cnt += 1;
    };
    let push_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32| {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
        *cnt += 1;
    };
    let q4_bytes = |n_elems: usize, seed: usize| -> Vec<u8> {
        let blocks = n_elems / 32;
        let mut out = Vec::with_capacity(blocks * 18);
        for b in 0..blocks {
            out.extend_from_slice(
                &half::f16::from_f32(0.02 + ((b + seed) % 3) as f32 * 0.005).to_le_bytes(),
            );
            for j in 0..16 {
                let lo = ((b * 3 + j * 5 + seed) % 16) as u8;
                let hi = ((b * 7 + j * 2 + seed) % 16) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    };
    let f32_vec = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut kv = Vec::new();
    let mut cnt = 0u64;
    push_str(&mut kv, &mut cnt, "general.architecture", "llama");
    push_u32(&mut kv, &mut cnt, "llama.vocab_size", 16);
    push_u32(&mut kv, &mut cnt, "llama.embedding_length", 32);
    push_u32(&mut kv, &mut cnt, "llama.block_count", 1);
    push_u32(&mut kv, &mut cnt, "llama.attention.head_count", 2);
    push_u32(&mut kv, &mut cnt, "llama.attention.head_count_kv", 2);
    push_u32(&mut kv, &mut cnt, "llama.attention.key_length", 16);
    push_u32(&mut kv, &mut cnt, "llama.feed_forward_length", 32);
    push_u32(&mut kv, &mut cnt, "llama.expert_count", 4);
    push_u32(&mut kv, &mut cnt, "llama.expert_used_count", 2);
    push_u32(&mut kv, &mut cnt, "llama.expert_feed_forward_length", 32);

    let ones32 = f32_vec(&[1.0f32; 32]);
    let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        ("token_embd.weight", vec![32, 16], 2, q4_bytes(16 * 32, 1)),
        ("output.weight", vec![32, 16], 2, q4_bytes(16 * 32, 2)),
        ("output_norm.weight", vec![32], 0, ones32.clone()),
        ("blk.0.attn_norm.weight", vec![32], 0, ones32.clone()),
        ("blk.0.ffn_norm.weight", vec![32], 0, ones32.clone()),
        ("blk.0.attn_q.weight", vec![32, 32], 2, q4_bytes(32 * 32, 3)),
        ("blk.0.attn_k.weight", vec![32, 32], 2, q4_bytes(32 * 32, 4)),
        ("blk.0.attn_v.weight", vec![32, 32], 2, q4_bytes(32 * 32, 5)),
        (
            "blk.0.attn_output.weight",
            vec![32, 32],
            2,
            q4_bytes(32 * 32, 6),
        ),
        (
            "blk.0.ffn_gate_inp.weight",
            vec![32, 4],
            0,
            f32_vec(&vec![0.1f32; 128]),
        ),
        // 3D fused MoE expert tensors [in=32, out=32, n_exp=4] (GGUF dims reversed -> [4, 32, 32])
        (
            "blk.0.ffn_gate_exps.weight",
            vec![32, 32, 4],
            2,
            q4_bytes(4 * 32 * 32, 7),
        ),
        (
            "blk.0.ffn_up_exps.weight",
            vec![32, 32, 4],
            2,
            q4_bytes(4 * 32 * 32, 8),
        ),
        (
            "blk.0.ffn_down_exps.weight",
            vec![32, 32, 4],
            2,
            q4_bytes(4 * 32 * 32, 9),
        ),
    ];

    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    file.extend_from_slice(&3u32.to_le_bytes());
    file.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    file.extend_from_slice(&cnt.to_le_bytes());
    file.extend_from_slice(&kv);

    let mut payload = Vec::new();
    for (name, dims, dtype, data) in &tensors {
        let pad = (32 - (payload.len() % 32)) % 32;
        payload.resize(payload.len() + pad, 0);
        let offset = payload.len() as u64;
        payload.extend_from_slice(data);
        file.extend_from_slice(&(name.len() as u64).to_le_bytes());
        file.extend_from_slice(name.as_bytes());
        file.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            file.extend_from_slice(&d.to_le_bytes());
        }
        file.extend_from_slice(&dtype.to_le_bytes());
        file.extend_from_slice(&offset.to_le_bytes());
    }
    let align_pad = (32 - (file.len() % 32)) % 32;
    file.resize(file.len() + align_pad, 0);
    file.extend_from_slice(&payload);
    std::fs::write(&gguf_path, &file).unwrap();

    let eager = ExecutionEngine::from_gguf(&gguf_path).unwrap();
    let packed = ExecutionEngine::from_gguf_packed(&gguf_path).unwrap();
    let eager_f32 = eager.weight_store_f32_bytes();
    let packed_f32 = packed.weight_store_f32_bytes();
    // Only 3 * 32-elem norms = 384 bytes in f32! All 3D fused experts + 2D weights stay in mmap!
    assert_eq!(
        packed_f32,
        3 * 32 * 4,
        "3D fused MoE experts must not expand into f32 WeightStore"
    );
    assert!(packed_f32 * 100 < eager_f32);

    let toks = [1u32, 2, 3];
    let ref_logits = eager.forward_logits(&toks).unwrap();
    let mmap_logits = packed.forward_logits(&toks).unwrap();
    let max_err = ref_logits
        .iter()
        .zip(mmap_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "3D MoE mmap parity max_err={max_err}");
    println!(
        "MOE3D_MMAP_PROOF eager_f32={}B packed_f32={}B ({:.1}x smaller) max_err={:.2e} moe_calls={}",
        eager_f32,
        packed_f32,
        eager_f32 as f64 / packed_f32 as f64,
        max_err,
        packed.runtime_stats().live_expert_total_calls
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_safetensors_mmap_air_ice_and_ptq1_0_gpu_wiring() {
    use air_engine::pipeline::KvCompressionMode;

    // 1. SafeTensors zero-copy mmap parity vs eager load on golden llama fixture
    let fixture_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/llama");
    let eager = ExecutionEngine::from_model_dir(&fixture_dir).unwrap();
    let mut mmap_eng = ExecutionEngine::from_model_dir_packed(&fixture_dir).unwrap();
    let packed_store = mmap_eng.packed_store().expect("safetensors packed store");
    assert!(packed_store.packed_bytes() > 0);
    let toks = [1u32, 2, 3];
    let ref_logits = eager.forward_logits(&toks).unwrap();
    let mmap_logits = mmap_eng.forward_logits(&toks).unwrap();
    let max_err = ref_logits
        .iter()
        .zip(mmap_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "SafeTensors mmap parity max_err={max_err}");

    // 2. air-ice live wiring: DuoAttention roles, TurboQuant/KIVI compression, Radix, NVMe spill
    mmap_eng.set_kv_compression(KvCompressionMode::TurboQuant);
    let kv: Vec<f32> = (0..128).map(|i| (i as f32 * 0.05).sin()).collect();
    let q_bytes = mmap_eng.compress_kv_slice(&kv, 64);
    assert!(!q_bytes.is_empty());
    let spill_dir = std::env::temp_dir().join(format!(
        "air_eng_spill_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    mmap_eng.enable_nvme_spill(spill_dir.clone(), true).unwrap();
    mmap_eng.spill_cold_bytes(0, &q_bytes).unwrap();
    let mut h = vec![1u32, 2, 3];
    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let _ = mmap_eng.step_speculative(&mut h, &params).unwrap();
    let st = mmap_eng.runtime_stats();
    assert!(st.duo_retrieval_heads > 0 && st.duo_streaming_heads > 0);
    assert!(st.kv_compressed_bytes < st.kv_uncompressed_bytes);
    assert_eq!(st.nvme_spill_bytes, q_bytes.len() as u64);
    assert!(st.radix_misses + st.radix_hits >= 1);
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[test]
fn test_engine_multilayer_graph_determinism_on_gqa_fixture() {
    use air_engine::placement::{plan_placement, HardwareBudget, HardwareTier};

    let Ok(loader) = air_hal::cuda::kernel_loader::CudaKernelLoader::load_default() else {
        return;
    };
    if loader.capture_multilayer_matmul_graph.is_none() {
        return;
    }

    let fixture_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/llama");
    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut first_tokens: Option<(Vec<u32>, Vec<u32>)> = None;
    for run in 0..3 {
        let mut gpu_eng = ExecutionEngine::from_model_dir(&fixture_dir).unwrap();
        let hw = HardwareBudget::default();
        let mut plan = plan_placement(
            "llama",
            &gpu_eng.forward_engine().config,
            &hw,
            256,
            2.0,
            0,
            0,
            0,
        );
        for c in &mut plan.components {
            c.tier = HardwareTier::GpuVram;
        }
        gpu_eng.set_placement_plan(Some(plan));

        let mut hg = vec![1u32, 2, 3];
        let t_gpu = gpu_eng.step_speculative(&mut hg, &params).unwrap();
        let t_gpu2 = gpu_eng.step_speculative(&mut hg, &params).unwrap();
        let st = gpu_eng.runtime_stats();
        assert!(
            st.gpu_graph_replays >= 4 || st.gpu_swa_decodes >= 1,
            "expected multi-layer CUDA graph replays (>=4) or GPU SWA decodes, got graph={} swa={}",
            st.gpu_graph_replays,
            st.gpu_swa_decodes
        );
        assert!(st.gpu_q4_matvecs > 0, "expected GPU Q4 matvecs to execute");
        if let Some((ref f1, ref f2)) = first_tokens {
            assert_eq!(t_gpu, *f1, "tok1 nondeterminism on run {run}");
            assert_eq!(t_gpu2, *f2, "tok2 nondeterminism on run {run}");
        } else {
            println!(
                "ENGINE_MULTILAYER_GRAPH_PROOF graph_replays={} gpu_swa_decodes={} gpu_q4_matvecs={} tok1={t_gpu:?} tok2={t_gpu2:?}",
                st.gpu_graph_replays, st.gpu_swa_decodes, st.gpu_q4_matvecs
            );
            first_tokens = Some((t_gpu, t_gpu2));
        }
    }
}
