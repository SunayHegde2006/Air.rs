use air_core::arch::moe::ExpertRouter;
use air_core::arch::primitives::{
    ArchSpec, DecayKind, Ffn, Flags, Gate, KvSharing, LayerPattern, LogitXform, LoopSchedule,
    Mixer, Norm, NormPlace, Position, Router,
};
use air_core::model::gguf_parser::{GgufFile, GGUF_MAGIC};
use air_core::model::safetensors::{
    parse_safetensors, parse_safetensors_auto, parse_safetensors_sharded, SafeTensorError,
};
use air_core::ops::forward::{
    gdn_chunked_ut, gdn_sequential, ArchForwardEngine, ForwardConfig, GdnDims, Mamba2Dims, MlaDims,
    PoolingKind, WeightStore,
};
use air_core::ops::hadamard::HadamardConfig;
use air_core::ops::math::{rms_norm, softmax};
use air_core::tokenizer::{BpeTokenizer, SentencePieceTokenizer, TiktokenTokenizer, Tokenizer};
use air_core::types::Shape;
use half::{bf16, f16};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

// ── Existing core tests ─────────────────────────────────────────────────────

#[test]
fn test_shape() {
    let shape = Shape::new(vec![1, 32, 128]);
    assert_eq!(shape.rank(), 3);
    assert_eq!(shape.num_elements(), 4096);
}

#[test]
fn test_rms_norm() {
    let input = vec![1.0, 2.0, 3.0, 4.0];
    let weight = vec![1.0, 1.0, 1.0, 1.0];
    let mut out = vec![0.0; 4];
    rms_norm(&input, &weight, &mut out, 1e-5);
    assert!((out[0] - 0.365148).abs() < 1e-3);
}

#[test]
fn test_softmax() {
    let mut x = vec![1.0, 2.0, 3.0];
    softmax(&mut x);
    let sum: f32 = x.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
}

#[test]
fn test_dot_product() {
    let a = [1.0, 2.0, 3.0];
    let b = [4.0, 5.0, 6.0];
    let res: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    assert_eq!(res, 32.0);
}

// ── Temp path helper ────────────────────────────────────────────────────────

fn unique_temp_path(name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "air_core_test_{}_{}_{}",
        std::process::id(),
        id,
        name
    ))
}

// ── 1. ArchSpec & HF config parsing tests ───────────────────────────────────

#[test]
fn test_archspec_from_hf_configs_and_layer_patterns() {
    let llama_json = r#"{"model_type":"llama","hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"rope_theta":500000.0}"#;
    let llama = ArchSpec::from_hf_config_json(llama_json).unwrap();
    assert_eq!(llama.mixer, Mixer::Sdpa);
    assert_eq!(llama.kv_sharing, KvSharing::Grouped(2));
    assert_eq!(llama.norm, Norm::RmsNorm);
    assert_eq!(llama.norm_place, NormPlace::Pre);
    assert_eq!(llama.ffn, Ffn::SwiGlu);
    assert_eq!(llama.mixer_for_layer(0), Mixer::Sdpa);

    let gemma2_json = r#"{"model_type":"gemma2","hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"sliding_window":64,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0}"#;
    let gemma2 = ArchSpec::from_hf_config_json(gemma2_json).unwrap();
    assert_eq!(gemma2.norm_place, NormPlace::Sandwich);
    assert_eq!(gemma2.ffn, Ffn::GeGlu);
    assert!(gemma2.flags.contains(Flags::TIED_EMBEDDINGS));
    assert_eq!(
        gemma2.logit_xform,
        LogitXform::Softcap {
            attn: 50.0,
            final_: 30.0
        }
    );
    assert_eq!(
        gemma2.mixer_for_layer(0),
        Mixer::SlidingWindow { window: 64 }
    );
    assert_eq!(gemma2.mixer_for_layer(1), Mixer::Sdpa);

    let gemma3_json = r#"{"model_type":"gemma3","hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"sliding_window":32,"sliding_window_pattern":6}"#;
    let gemma3 = ArchSpec::from_hf_config_json(gemma3_json).unwrap();
    assert!(gemma3.flags.contains(Flags::QK_NORM));
    assert!(gemma3.flags.contains(Flags::TIED_EMBEDDINGS));
    assert_eq!(
        gemma3.mixer_for_layer(4),
        Mixer::SlidingWindow { window: 32 }
    );
    assert_eq!(gemma3.mixer_for_layer(5), Mixer::Sdpa);

    let qwen3_next_json = r#"{"model_type":"qwen3_next","hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"linear_key_head_dim":16,"full_attention_interval":4,"partial_rotary_factor":0.25}"#;
    let qwen3_next = ArchSpec::from_hf_config_json(qwen3_next_json).unwrap();
    assert_eq!(qwen3_next.norm, Norm::RmsNormZeroCentered);
    assert_eq!(qwen3_next.gate, Gate::OutputGate);
    assert_eq!(
        qwen3_next.mixer_for_layer(0),
        Mixer::GatedDeltaNet {
            d_state: 16,
            channel_gate: false
        }
    );
    assert_eq!(qwen3_next.mixer_for_layer(3), Mixer::Sdpa);

    let ds_json = r#"{"model_type":"deepseek_v2","hidden_size":64,"num_attention_heads":4,"kv_lora_rank":32,"qk_rope_head_dim":8,"n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":2,"n_group":2,"topk_group":1}"#;
    let ds = ArchSpec::from_hf_config_json(ds_json).unwrap();
    assert_eq!(
        ds.mixer,
        Mixer::Mla {
            d_latent: 32,
            d_rope: 8
        }
    );
    assert_eq!(ds.kv_sharing, KvSharing::Latent(32));
    assert_eq!(
        ds.ffn,
        Ffn::MoeShared {
            n_routed: 8,
            n_shared: 1,
            k: 2,
            router: Router::GroupLimitedGreedy {
                n_groups: 2,
                topk_groups: 1
            }
        }
    );

    let mamba2_json =
        r#"{"model_type":"mamba2","hidden_size":64,"state_size":16,"conv_kernel":4,"n_groups":2}"#;
    let mamba2 = ArchSpec::from_hf_config_json(mamba2_json).unwrap();
    assert_eq!(
        mamba2.mixer,
        Mixer::Mamba2 {
            d_state: 16,
            d_conv: 4,
            n_groups: 2
        }
    );

    let bert_json = r#"{"model_type":"bert","hidden_size":64,"num_attention_heads":4}"#;
    let bert = ArchSpec::from_hf_config_json(bert_json).unwrap();
    assert_eq!(bert.norm, Norm::LayerNorm);
    assert_eq!(bert.norm_place, NormPlace::Post);
    assert_eq!(bert.ffn, Ffn::Gelu);
    assert!(bert.flags.contains(Flags::BIDIRECTIONAL));

    let explicit = ArchSpec {
        layer_pattern: LayerPattern::Explicit(vec![
            Mixer::Mamba2 {
                d_state: 16,
                d_conv: 4,
                n_groups: 1,
            },
            Mixer::Sdpa,
        ]),
        ..llama
    };
    assert!(matches!(explicit.mixer_for_layer(0), Mixer::Mamba2 { .. }));
    assert_eq!(explicit.mixer_for_layer(1), Mixer::Sdpa);
}

// ── 2. SafeTensors loader tests ─────────────────────────────────────────────

fn build_safetensors_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut payload = Vec::new();
    let mut meta = serde_json::Map::new();
    meta.insert("__metadata__".into(), serde_json::json!({ "format": "pt" }));
    for &(name, dtype, shape, bytes) in entries {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        meta.insert(
            name.into(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(meta)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

#[test]
fn test_safetensors_single_and_dtypes() {
    let f32_vals = [1.5f32, -2.25f32];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16_bytes: Vec<u8> = [0.5f32, -3.0f32]
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let bf16_bytes: Vec<u8> = [4.0f32, -0.5f32]
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let i8_bytes: Vec<u8> = vec![(-7i8) as u8, 12u8];
    let u8_bytes: Vec<u8> = vec![200u8, 5u8];

    let raw = build_safetensors_bytes(&[
        ("t_f32", "F32", &[2], &f32_bytes),
        ("t_f16", "F16", &[2], &f16_bytes),
        ("t_bf16", "BF16", &[2], &bf16_bytes),
        ("t_i8", "I8", &[2], &i8_bytes),
        ("t_u8", "U8", &[2], &u8_bytes),
    ]);

    let path = unique_temp_path("dtypes.safetensors");
    fs::write(&path, &raw).unwrap();

    let model = parse_safetensors(&path).unwrap();
    assert_eq!(model.n_shards, 1);
    assert_eq!(model.len(), 5);
    assert_eq!(model.read_f32_vec("t_f32").unwrap(), vec![1.5, -2.25]);
    assert_eq!(model.read_f32_vec("t_f16").unwrap(), vec![0.5, -3.0]);
    assert_eq!(model.read_f32_vec("t_bf16").unwrap(), vec![4.0, -0.5]);
    assert_eq!(model.read_f32_vec("t_i8").unwrap(), vec![-7.0, 12.0]);
    assert_eq!(model.read_f32_vec("t_u8").unwrap(), vec![200.0, 5.0]);

    let _ = fs::remove_file(&path);
}

#[test]
fn test_safetensors_sharded_and_auto_and_errors() {
    let dir = unique_temp_path("sharded_st");
    fs::create_dir_all(&dir).unwrap();

    let s1 = dir.join("model-00001-of-00002.safetensors");
    let s2 = dir.join("model-00002-of-00002.safetensors");
    let idx = dir.join("model.safetensors.index.json");

    let b1: Vec<u8> = [1.0f32, 2.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let b2: Vec<u8> = [3.0f32, 4.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(&s1, build_safetensors_bytes(&[("a", "F32", &[2], &b1)])).unwrap();
    fs::write(&s2, build_safetensors_bytes(&[("b", "F32", &[2], &b2)])).unwrap();
    fs::write(
        &idx,
        serde_json::json!({
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();

    let m_sharded = parse_safetensors_sharded(&idx).unwrap();
    assert_eq!(m_sharded.n_shards, 2);
    assert_eq!(m_sharded.read_f32_vec("a").unwrap(), vec![1.0, 2.0]);
    assert_eq!(m_sharded.read_f32_vec("b").unwrap(), vec![3.0, 4.0]);

    let m_auto_dir = parse_safetensors_auto(&dir).unwrap();
    assert_eq!(m_auto_dir.n_shards, 2);

    // Header too large rejection
    let bad_path = dir.join("bad.safetensors");
    let mut bad = vec![0u8; 16];
    bad[..8].copy_from_slice(&(500_000_000u64).to_le_bytes());
    fs::write(&bad_path, &bad).unwrap();
    assert!(matches!(
        parse_safetensors(&bad_path),
        Err(SafeTensorError::HeaderTooLarge(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

// ── 3. GGUF tensor payload reader & bounds safety tests ─────────────────────

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

#[test]
fn test_gguf_payload_read_and_dequant_f32_f16_q4_0_q8_0() {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&3u32.to_le_bytes()); // version 3
    hdr.extend_from_slice(&4u64.to_le_bytes()); // tensor_count
    hdr.extend_from_slice(&1u64.to_le_bytes()); // kv_count

    // 1 KV: general.alignment = 32
    write_gguf_string(&mut hdr, "general.alignment");
    hdr.extend_from_slice(&4u32.to_le_bytes()); // Uint32
    hdr.extend_from_slice(&32u32.to_le_bytes());

    // Tensor payloads
    let mut payloads = Vec::new();

    // 1) F32 [4]
    let off_f32 = payloads.len() as u64;
    for v in [1.0f32, -2.5, 3.25, 0.0] {
        payloads.extend_from_slice(&v.to_le_bytes());
    }

    // 2) F16 [4]
    let off_f16 = payloads.len() as u64;
    for v in [0.5f32, -1.5, 2.0, 4.0] {
        payloads.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }

    // 3) Q4_0 [32]: scale d = 2.0, qs[j] = ((j+8) & 0xF) for low nibble?
    // Set low nibble = 9 (9-8=+1 -> indices 0..16 = +2.0), high nibble = 6 (6-8=-2 -> indices 16..32 = -4.0)
    let off_q4 = payloads.len() as u64;
    payloads.extend_from_slice(&f16::from_f32(2.0).to_le_bytes());
    for _ in 0..16 {
        payloads.push((6u8 << 4) | 9u8);
    }

    // 4) Q8_0 [32]: scale d = 0.5, quants = i as i8 (indices 0..32 -> 0.0, 0.5, ..., 15.5)
    let off_q8 = payloads.len() as u64;
    payloads.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
    for i in 0..32i8 {
        payloads.push(i as u8);
    }

    // Tensor infos: (name, dims, type_id, offset)
    let specs = [
        ("t_f32", 4u64, 0u32, off_f32),
        ("t_f16", 4u64, 1u32, off_f16),
        ("t_q4", 32u64, 2u32, off_q4),
        ("t_q8", 32u64, 8u32, off_q8),
    ];
    for (name, dim0, ty, off) in specs {
        write_gguf_string(&mut hdr, name);
        hdr.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        hdr.extend_from_slice(&dim0.to_le_bytes());
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }

    // Pad to 32-byte alignment
    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    hdr.extend_from_slice(&payloads);

    let path = unique_temp_path("valid.gguf");
    fs::write(&path, &hdr).unwrap();

    let gguf = GgufFile::open(&path).unwrap();
    assert_eq!(gguf.read_tensor_bytes("t_f32").unwrap().len(), 16);
    assert_eq!(
        gguf.read_tensor_f32("t_f32").unwrap(),
        vec![1.0, -2.5, 3.25, 0.0]
    );
    assert_eq!(
        gguf.read_tensor_f32("t_f16").unwrap(),
        vec![0.5, -1.5, 2.0, 4.0]
    );

    let q4 = gguf.read_tensor_f32("t_q4").unwrap();
    assert_eq!(q4.len(), 32);
    for i in 0..16 {
        assert!((q4[i] - 2.0).abs() < 1e-5);
        assert!((q4[i + 16] - (-4.0)).abs() < 1e-5);
    }

    let q8 = gguf.read_tensor_f32("t_q8").unwrap();
    assert_eq!(q8.len(), 32);
    for (i, &val) in q8.iter().enumerate() {
        assert!((val - (i as f32 * 0.5)).abs() < 1e-5);
    }

    let _ = fs::remove_file(&path);
}

#[test]
fn test_gguf_rejects_malformed_headers_without_panic() {
    // Absurd tensor count / string length must fail gracefully with Err
    let mut bad = Vec::new();
    bad.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    bad.extend_from_slice(&3u32.to_le_bytes());
    bad.extend_from_slice(&u64::MAX.to_le_bytes()); // tensor_count = u64::MAX
    bad.extend_from_slice(&0u64.to_le_bytes());
    bad.resize(64, 0);

    let path = unique_temp_path("bad_counts.gguf");
    fs::write(&path, &bad).unwrap();
    assert!(GgufFile::open(&path).is_err());
    let _ = fs::remove_file(&path);
}

// ── 4. Tokenizer tests (BPE, SentencePiece Viterbi, Tiktoken) ───────────────

#[test]
fn test_bpe_merges_and_byte_level() {
    // Subword rank test: merges ("a","b")->0, ("b","c")->1, ("ab","c")->2
    let mut vocab = HashMap::new();
    for (i, s) in ["a", "b", "c", "ab", "bc", "abc"].iter().enumerate() {
        vocab.insert((*s).to_string(), i as u32);
    }
    let mut merges = HashMap::new();
    merges.insert(("a".into(), "b".into()), 0);
    merges.insert(("b".into(), "c".into()), 1);
    merges.insert(("ab".into(), "c".into()), 2);

    let tok = BpeTokenizer::new(vocab, merges, None, None);
    // "abc" merges ("a","b") first (rank 0) -> ["ab", "c"], then ("ab","c") -> ["abc"] (id 5)
    assert_eq!(tok.encode("abc", false).unwrap(), vec![5]);

    // Without ("ab","c") merge, ("a","b") still beats ("b","c") -> [3 ("ab"), 2 ("c")]
    let mut vocab2 = HashMap::new();
    for (i, s) in ["a", "b", "c", "ab", "bc"].iter().enumerate() {
        vocab2.insert((*s).to_string(), i as u32);
    }
    let mut merges2 = HashMap::new();
    merges2.insert(("a".into(), "b".into()), 0);
    merges2.insert(("b".into(), "c".into()), 1);
    let tok2 = BpeTokenizer::new(vocab2, merges2, None, None);
    assert_eq!(tok2.encode("abc", false).unwrap(), vec![3, 2]);

    // Byte-level BPE with "Ġ"
    let mut bv = HashMap::new();
    bv.insert("h".into(), 0);
    bv.insert("i".into(), 1);
    bv.insert("\u{0120}".into(), 2);
    bv.insert("hi".into(), 3);
    bv.insert("\u{0120}hi".into(), 4);
    let mut bm = HashMap::new();
    bm.insert(("h".into(), "i".into()), 0);
    bm.insert(("\u{0120}".into(), "hi".into()), 1);
    let btok = BpeTokenizer::new(bv, bm, Some(10), Some(11));
    let ids = btok.encode("hi hi", true).unwrap();
    assert_eq!(ids, vec![10, 3, 4, 11]);
    assert_eq!(btok.decode(&ids).unwrap(), "hi hi");
}

#[test]
fn test_sentencepiece_viterbi_dp() {
    // Greedy longest-match from left would pick "▁ab" (len 3, score -5.0) + "c" (-5.0) = -10.0.
    // Viterbi DP MUST pick "▁a" (-0.5) + "bc" (-0.5) = -1.0!
    let mut vocab = HashMap::new();
    vocab.insert("\u{2581}a".into(), 1);
    vocab.insert("\u{2581}ab".into(), 2);
    vocab.insert("bc".into(), 3);
    vocab.insert("c".into(), 4);

    let mut scores = HashMap::new();
    scores.insert(1, -0.5);
    scores.insert(2, -5.0);
    scores.insert(3, -0.5);
    scores.insert(4, -5.0);

    let sp = SentencePieceTokenizer::new(vocab, scores, Some(0), Some(9));
    let ids = sp.encode("abc", false).unwrap();
    assert_eq!(ids, vec![1, 3]);
    assert_eq!(sp.decode(&ids).unwrap(), "abc");
}

#[test]
fn test_tiktoken_special_tokens_and_bpe_ranks() {
    let mut encoder = HashMap::new();
    encoder.insert(b"a".to_vec(), 0);
    encoder.insert(b"b".to_vec(), 1);
    encoder.insert(b"c".to_vec(), 2);
    encoder.insert(b"ab".to_vec(), 3); // rank 3 < rank 4
    encoder.insert(b"bc".to_vec(), 4);

    let mut specials = HashMap::new();
    specials.insert("<|im_start|>".into(), 100);
    specials.insert("<|im_end|>".into(), 101);

    let tk = TiktokenTokenizer::new(encoder, specials, None, None);
    let ids = tk.encode("<|im_start|>abc<|im_end|>", false).unwrap();
    // "abc" merges "ab" (rank 3) + "c" (2)
    assert_eq!(ids, vec![100, 3, 2, 101]);
    assert_eq!(tk.decode(&ids).unwrap(), "<|im_start|>abc<|im_end|>");
}

// ── 5. ExpertRouter tests ───────────────────────────────────────────────────

#[test]
fn test_expert_router_partition_and_policies() {
    let mut router = ExpertRouter::new(8, 2);
    assert_eq!(router.route_target_gpu(0), 0);
    assert_eq!(router.route_target_gpu(1), 1);
    assert_eq!(router.route_target_gpu(6), 0);
    router.set_target_gpu(6, 3);
    assert_eq!(router.route_target_gpu(6), 3);

    // Softmax top-k
    let logits = [1.0f32, 5.0, 2.0, 0.0];
    let (idx, w) = router.route(&Router::Softmax, &logits, 2, None, true, 1.0);
    assert_eq!(idx, vec![1, 2]);
    assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);

    // SigmoidBias: bias shifts selection, NOT output weights
    let logits2 = [0.0f32, 0.0, 1.0, -5.0];
    let bias = [0.0f32, 5.0, 0.0, 0.0]; // pushes expert 1 to top even though logit is 0.0
    let (idx2, w2) = router.route(&Router::SigmoidBias, &logits2, 2, Some(&bias), false, 1.0);
    assert_eq!(idx2, vec![1, 2]);
    assert!((w2[0] - 0.5).abs() < 1e-5); // sigmoid(0.0) = 0.5 (unbiased!)

    // GroupLimitedGreedy: 2 groups of 2 experts, topk_groups = 1
    // Group 0: [10.0, 0.0], Group 1: [5.0, 4.9]
    // Softmax group max: Group 0 has expert 0 (largest), so only Group 0 experts [0, 1] are eligible for k=2!
    let logits3 = [10.0f32, 0.0, 5.0, 4.9];
    let (idx3, _) = router.route(
        &Router::GroupLimitedGreedy {
            n_groups: 2,
            topk_groups: 1,
        },
        &logits3,
        2,
        None,
        true,
        1.0,
    );
    assert_eq!(idx3, vec![0, 1]);
}

// ── 6. Forward Engine & embed() tests across ALL 7 architectures ────────────

fn make_f32_safetensors_file(path: &PathBuf, weights: &[(String, Vec<usize>, Vec<f32>)]) {
    let owned: Vec<(&str, &str, &[usize], Vec<u8>)> = weights
        .iter()
        .map(|(n, s, d)| {
            let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
            (n.as_str(), "F32", s.as_slice(), bytes)
        })
        .collect();
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, s, b)| (*n, *dt, *s, b.as_slice()))
        .collect();
    let mut f = fs::File::create(path).unwrap();
    f.write_all(&build_safetensors_bytes(&refs)).unwrap();
}

#[test]
fn test_forward_llama_from_safetensors() {
    let json = r#"{
        "model_type": "llama",
        "vocab_size": 4,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();

    let tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![4, 4],
            vec![
                1.0, 0.0, 0.0, 0.0, // tok 0
                0.0, 1.0, 0.0, 0.0, // tok 1
                0.0, 0.0, 1.0, 0.0, // tok 2
                0.0, 0.0, 0.0, 1.0, // tok 3
            ],
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![4],
            vec![1.0; 4],
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![4, 4],
            vec![0.1; 16],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![2, 4],
            vec![0.1; 8],
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![2, 4],
            vec![0.2; 8],
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![4, 4],
            vec![0.1; 16],
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![4],
            vec![1.0; 4],
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![4, 4],
            vec![0.2; 16],
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![4, 4],
            vec![0.3; 16],
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![4, 4],
            vec![0.1; 16],
        ),
        ("model.norm.weight".into(), vec![4], vec![1.0; 4]),
        (
            "lm_head.weight".into(),
            vec![4, 4],
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        ),
    ];

    let st_path = unique_temp_path("llama_ref.safetensors");
    make_f32_safetensors_file(&st_path, &tensors);
    let model = parse_safetensors(&st_path).unwrap();
    let engine = ArchForwardEngine::from_safetensors(cfg, &model).unwrap();

    let logits = engine.forward_logits(&[1, 2]).unwrap();
    assert_eq!(logits.len(), 2 * 4);
    assert!(logits.iter().all(|v| v.is_finite()));
    // Token 1 starts with [0,1,0,0] so logit[1] > logit[0]
    assert!(logits[1] > logits[0]);

    let _ = fs::remove_file(&st_path);
}

#[test]
fn test_forward_gemma2_swa_sandwich_softcap_geglu_tied() {
    let json = r#"{
        "model_type": "gemma2",
        "vocab_size": 4,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "sliding_window": 2,
        "query_pre_attn_scalar": 4.0,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0
    }"#;
    let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    cfg.norm_unit_offset = false;
    cfg.embed_scale = 1.0;

    let mut w = WeightStore::new();
    // No lm_head -> exercises TIED_EMBEDDINGS fallback!
    w.insert(
        "model.embed_tokens.weight",
        vec![4, 4],
        vec![
            1.0, 0.0, 0.0, 0.0, // tok 0
            0.0, 1.0, 0.0, 0.0, // tok 1
            0.0, 0.0, 1.0, 0.0, // tok 2
            10.0, 10.0, 10.0, 10.0, // tok 3 (huge so final softcap=30 is exercised!)
        ],
    )
    .unwrap();
    for l in 0..2 {
        w.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![2, 4],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![2, 4],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.pre_feedforward_layernorm.weight"),
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![4, 4],
            vec![0.2; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![4, 4],
            vec![0.2; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.post_feedforward_layernorm.weight"),
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
    }
    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();

    let engine = ArchForwardEngine::new(cfg, w);
    let logits = engine.forward_logits(&[3, 0, 1, 2]).unwrap();
    assert_eq!(logits.len(), 16);
    // Final logit softcapping bounds every logit strictly inside (-30, 30)
    assert!(logits.iter().all(|&v| v.abs() < 30.0));
}

#[test]
fn test_forward_gemma3_5_to_1_swa_qknorm() {
    let json = r#"{
        "model_type": "gemma3",
        "vocab_size": 4,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 6,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "sliding_window": 2,
        "sliding_window_pattern": 6
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![4, 4], vec![0.5; 16])
        .unwrap();
    for l in 0..6 {
        w.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![2, 4],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![2, 4],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.q_norm.weight"),
            vec![2],
            vec![0.0; 2],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            vec![2],
            vec![0.0; 2],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.pre_feedforward_layernorm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.post_feedforward_layernorm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
    }
    w.insert("model.norm.weight", vec![4], vec![0.0; 4])
        .unwrap();

    let engine = ArchForwardEngine::new(cfg, w);
    let logits = engine.forward_logits(&[0, 1, 2, 3]).unwrap();
    assert_eq!(logits.len(), 16);
    assert!(logits.iter().all(|v| v.is_finite() && *v != 0.0));
}

#[test]
fn test_gdn_chunked_ut_matches_sequential_both_modes() {
    let seq_len = 150;
    let num_k_heads = 2;
    let num_v_heads = 4;
    let dk = 8;
    let dv = 8;

    let mut q = vec![0.0f32; seq_len * num_k_heads * dk];
    let mut k = vec![0.0f32; seq_len * num_k_heads * dk];
    let mut v = vec![0.0f32; seq_len * num_v_heads * dv];
    let mut alphas = vec![0.0f32; seq_len * num_v_heads];
    let mut betas = vec![0.0f32; seq_len * num_v_heads];

    for (i, x) in q.iter_mut().enumerate() {
        *x = ((i % 13) as f32 - 6.0) * 0.05;
    }
    for (i, x) in k.iter_mut().enumerate() {
        *x = ((i % 11) as f32 - 5.0) * 0.05;
    }
    for (i, x) in v.iter_mut().enumerate() {
        *x = ((i % 17) as f32 - 8.0) * 0.04;
    }
    for (i, a) in alphas.iter_mut().enumerate() {
        *a = 0.85 + 0.1 * ((i % 5) as f32 / 5.0);
    }
    for (i, b) in betas.iter_mut().enumerate() {
        *b = 0.2 + 0.5 * ((i % 7) as f32 / 7.0);
    }

    for decay_before_read in [false, true] {
        let seq_out = gdn_sequential(
            &q,
            &k,
            &v,
            &alphas,
            &betas,
            seq_len,
            num_k_heads,
            num_v_heads,
            dk,
            dv,
            decay_before_read,
        );
        let chunk_out = gdn_chunked_ut(
            &q,
            &k,
            &v,
            &alphas,
            &betas,
            seq_len,
            num_k_heads,
            num_v_heads,
            dk,
            dv,
            64,
            decay_before_read,
        );
        let max_diff = seq_out
            .iter()
            .zip(chunk_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "decay_before_read={decay_before_read} max_diff={max_diff}"
        );
    }
}

#[test]
fn test_forward_qwen3_next_hybrid_gdn_and_gated_attn() {
    let json = r#"{
        "model_type": "qwen3_next",
        "vocab_size": 8,
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 2,
        "full_attention_interval": 4,
        "partial_rotary_factor": 0.5
    }"#;
    let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    cfg.gdn = Some(GdnDims {
        num_k_heads: 2,
        num_v_heads: 2,
        key_head_dim: 4,
        value_head_dim: 4,
        conv_kernel: 2,
    });

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 8], vec![0.25; 64])
        .unwrap();

    // Layers 0, 1, 2: GatedDeltaNet
    for l in 0..3 {
        w.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![8],
            vec![0.0; 8],
        )
        .unwrap();
        let p = format!("model.layers.{l}.linear_attn");
        // qkvz: 2*4 + 2*4 + 2*4 + 2*4 = 32 rows x 8 cols
        w.insert(
            format!("{p}.in_proj_qkvz.weight"),
            vec![32, 8],
            vec![0.05; 256],
        )
        .unwrap();
        w.insert(format!("{p}.in_proj_ba.weight"), vec![4, 8], vec![0.1; 32])
            .unwrap();
        w.insert(format!("{p}.conv1d.weight"), vec![24, 1, 2], vec![0.2; 48])
            .unwrap();
        w.insert(format!("{p}.A_log"), vec![2], vec![-1.0, -0.5])
            .unwrap();
        w.insert(format!("{p}.dt_bias"), vec![2], vec![0.1, 0.1])
            .unwrap();
        w.insert(format!("{p}.norm.weight"), vec![4], vec![1.0; 4])
            .unwrap();
        w.insert(format!("{p}.out_proj.weight"), vec![8, 8], vec![0.1; 64])
            .unwrap();

        w.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![8],
            vec![0.0; 8],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![8, 8],
            vec![0.1; 64],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![8, 8],
            vec![0.1; 64],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![8, 8],
            vec![0.1; 64],
        )
        .unwrap();
    }

    // Layer 3: Gated Attention (2*n_heads*head_dim = 16 rows in q_proj, zero-centered QK norm)
    w.insert(
        "model.layers.3.input_layernorm.weight",
        vec![8],
        vec![0.0; 8],
    )
    .unwrap();
    w.insert(
        "model.layers.3.self_attn.q_proj.weight",
        vec![16, 8],
        vec![0.08; 128],
    )
    .unwrap();
    w.insert(
        "model.layers.3.self_attn.k_proj.weight",
        vec![4, 8],
        vec![0.08; 32],
    )
    .unwrap();
    w.insert(
        "model.layers.3.self_attn.v_proj.weight",
        vec![4, 8],
        vec![0.08; 32],
    )
    .unwrap();
    w.insert(
        "model.layers.3.self_attn.o_proj.weight",
        vec![8, 8],
        vec![0.08; 64],
    )
    .unwrap();
    w.insert(
        "model.layers.3.self_attn.q_norm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.3.self_attn.k_norm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.3.post_attention_layernorm.weight",
        vec![8],
        vec![0.0; 8],
    )
    .unwrap();
    w.insert(
        "model.layers.3.mlp.gate_proj.weight",
        vec![8, 8],
        vec![0.1; 64],
    )
    .unwrap();
    w.insert(
        "model.layers.3.mlp.up_proj.weight",
        vec![8, 8],
        vec![0.1; 64],
    )
    .unwrap();
    w.insert(
        "model.layers.3.mlp.down_proj.weight",
        vec![8, 8],
        vec![0.1; 64],
    )
    .unwrap();

    w.insert("model.norm.weight", vec![8], vec![0.0; 8])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 8], vec![0.2; 64])
        .unwrap();

    let engine = ArchForwardEngine::new(cfg, w);
    let logits = engine.forward_logits(&[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(logits.len(), 5 * 8);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_forward_deepseek_v2_mla_absorbed_matches_unabsorbed() {
    // 1-layer MLA without FFN/norm complexity? No, run full layer and compare absorbed MLA mixer output vs explicit up-projected K/V!
    let json = r#"{
        "model_type": "deepseek_v2",
        "vocab_size": 4,
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 3,
        "qk_rope_head_dim": 2,
        "v_head_dim": 3
    }"#;
    let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    cfg.mla = Some(MlaDims {
        q_lora_rank: None,
        kv_lora_rank: 4,
        qk_nope_head_dim: 3,
        qk_rope_head_dim: 2,
        v_head_dim: 3,
    });

    // Deterministic varied weights
    let mk = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * seed)
            .collect()
    };

    let q_w = mk(2 * 5 * 8, 0.05); // [10, 8]
    let kva_w = mk((4 + 2) * 8, 0.05); // [6, 8]
    let kv_norm_w = vec![1.0f32; 4];
    let kvb_w = mk(2 * (3 + 3) * 4, 0.05); // [12, 4]
    let o_w = mk(8 * (2 * 3), 0.05); // [8, 6]

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![4, 8], mk(32, 0.1))
        .unwrap();
    w.insert(
        "model.layers.0.input_layernorm.weight",
        vec![8],
        vec![1.0; 8],
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.q_proj.weight",
        vec![10, 8],
        q_w.clone(),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        vec![6, 8],
        kva_w.clone(),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.kv_a_layernorm.weight",
        vec![4],
        kv_norm_w.clone(),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.kv_b_proj.weight",
        vec![12, 4],
        kvb_w.clone(),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.o_proj.weight",
        vec![8, 6],
        o_w.clone(),
    )
    .unwrap();
    // Zero-weight FFN so final hidden = after-attention (with residual)
    w.insert(
        "model.layers.0.post_attention_layernorm.weight",
        vec![8],
        vec![1.0; 8],
    )
    .unwrap();
    w.insert(
        "model.layers.0.mlp.gate_proj.weight",
        vec![8, 8],
        vec![0.0; 64],
    )
    .unwrap();
    w.insert(
        "model.layers.0.mlp.up_proj.weight",
        vec![8, 8],
        vec![0.0; 64],
    )
    .unwrap();
    w.insert(
        "model.layers.0.mlp.down_proj.weight",
        vec![8, 8],
        vec![0.0; 64],
    )
    .unwrap();
    // No final norm? Include identity final norm and identity lm_head
    w.insert("model.norm.weight", vec![8], vec![1.0; 8])
        .unwrap();
    let mut eye = vec![0.0f32; 4 * 8];
    for i in 0..4 {
        eye[i * 8 + i] = 1.0;
    }
    w.insert("lm_head.weight", vec![4, 8], eye).unwrap();

    let engine = ArchForwardEngine::new(cfg, w.clone());
    let absorbed_hidden = engine.forward_hidden(&[0, 1, 2]).unwrap();

    // Now compute explicit un-absorbed MLA reference on the exact same inputs!
    let (_, emb_w) = w.get("model.embed_tokens.weight").unwrap();
    let seq_len = 3;
    let h_dim = 8;
    let mut x_emb = vec![0.0f32; seq_len * h_dim];
    for t in 0..seq_len {
        x_emb[t * h_dim..(t + 1) * h_dim].copy_from_slice(&emb_w[t * h_dim..(t + 1) * h_dim]);
    }
    let mut normed = vec![0.0f32; seq_len * h_dim];
    for t in 0..seq_len {
        rms_norm(
            &x_emb[t * h_dim..(t + 1) * h_dim],
            &[1.0; 8],
            &mut normed[t * h_dim..(t + 1) * h_dim],
            1e-5,
        );
    }

    let matmul = |a: &[f32], rows: usize, k: usize, b: &[f32], cols: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = (0..k).map(|i| a[r * k + i] * b[c * k + i]).sum();
            }
        }
        out
    };
    let q_all = matmul(&normed, seq_len, 8, &q_w, 10);
    let kva_all = matmul(&normed, seq_len, 8, &kva_w, 6);

    let mut c_kv = vec![0.0f32; seq_len * 4];
    let mut k_r = vec![0.0f32; seq_len * 2];
    for t in 0..seq_len {
        rms_norm(
            &kva_all[t * 6..t * 6 + 4],
            &kv_norm_w,
            &mut c_kv[t * 4..(t + 1) * 4],
            1e-5,
        );
        k_r[t * 2..(t + 1) * 2].copy_from_slice(&kva_all[t * 6 + 4..t * 6 + 6]);
    }
    // Up-project c_kv via kv_b_proj
    let kv_up = matmul(&c_kv, seq_len, 4, &kvb_w, 12);

    let mut q_nope = vec![0.0f32; seq_len * 2 * 3];
    let mut q_r = vec![0.0f32; seq_len * 2 * 2];
    for t in 0..seq_len {
        for h in 0..2 {
            q_nope[(t * 2 + h) * 3..(t * 2 + h + 1) * 3]
                .copy_from_slice(&q_all[t * 10 + h * 5..t * 10 + h * 5 + 3]);
            q_r[(t * 2 + h) * 2..(t * 2 + h + 1) * 2]
                .copy_from_slice(&q_all[t * 10 + h * 5 + 3..t * 10 + h * 5 + 5]);
        }
        air_core::arch::rope::apply_rope(
            &mut q_r[t * 4..(t + 1) * 4],
            &mut k_r[t * 2..(t + 1) * 2],
            2,
            t,
            10000.0,
        );
    }

    let scale = 1.0 / (5.0f32).sqrt();
    let mut attn_v = vec![0.0f32; seq_len * 6];
    for t in 0..seq_len {
        for h in 0..2 {
            let mut sc = vec![0.0f32; t + 1];
            for s in 0..=t {
                let qn = &q_nope[(t * 2 + h) * 3..(t * 2 + h + 1) * 3];
                let kn = &kv_up[s * 12 + h * 6..s * 12 + h * 6 + 3];
                let qr = &q_r[(t * 2 + h) * 2..(t * 2 + h + 1) * 2];
                let kr = &k_r[s * 2..(s + 1) * 2];
                let d_nope: f32 = qn.iter().zip(kn).map(|(a, b)| a * b).sum();
                let d_rope: f32 = qr.iter().zip(kr).map(|(a, b)| a * b).sum();
                sc[s] = (d_nope + d_rope) * scale;
            }
            softmax(&mut sc);
            for s in 0..=t {
                let vv = &kv_up[s * 12 + h * 6 + 3..s * 12 + h * 6 + 6];
                for d in 0..3 {
                    attn_v[t * 6 + h * 3 + d] += sc[s] * vv[d];
                }
            }
        }
    }
    let attn_out = matmul(&attn_v, seq_len, 6, &o_w, 8);
    let res: Vec<f32> = x_emb
        .iter()
        .zip(attn_out.iter())
        .map(|(a, b)| a + b)
        .collect();
    let mut ref_hidden = vec![0.0f32; seq_len * 8];
    for t in 0..seq_len {
        rms_norm(
            &res[t * 8..(t + 1) * 8],
            &[1.0; 8],
            &mut ref_hidden[t * 8..(t + 1) * 8],
            1e-5,
        );
    }

    let max_diff = absorbed_hidden
        .iter()
        .zip(ref_hidden.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "absorbed MLA differed from unabsorbed by {max_diff}"
    );
}

#[test]
fn test_forward_mamba2_ssm_recurrence() {
    let json = r#"{
        "model_type": "mamba2",
        "vocab_size": 4,
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_heads": 2,
        "head_dim": 4,
        "expand": 2,
        "state_size": 4,
        "conv_kernel": 2,
        "n_groups": 1
    }"#;
    let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    cfg.mamba2 = Some(Mamba2Dims {
        num_heads: 2,
        head_dim: 4,
        d_state: 4,
        d_conv: 2,
        n_groups: 1,
        norm_before_gate: false,
    });

    // d_inner = 8, bc_dim = 4, conv_dim = 8 + 8 = 16, in_proj out = 8 + 16 + 2 = 26
    let mut w = WeightStore::new();
    w.insert("backbone.embeddings.weight", vec![4, 4], vec![0.3; 16])
        .unwrap();
    w.insert("backbone.layers.0.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert(
        "backbone.layers.0.mixer.in_proj.weight",
        vec![26, 4],
        vec![0.05; 104],
    )
    .unwrap();
    w.insert(
        "backbone.layers.0.mixer.conv1d.weight",
        vec![16, 1, 2],
        vec![0.2; 32],
    )
    .unwrap();
    w.insert("backbone.layers.0.mixer.A_log", vec![2], vec![-1.0, -1.0])
        .unwrap();
    w.insert("backbone.layers.0.mixer.dt_bias", vec![2], vec![0.1, 0.1])
        .unwrap();
    w.insert("backbone.layers.0.mixer.D", vec![2], vec![1.0, 1.0])
        .unwrap();
    w.insert("backbone.layers.0.mixer.norm.weight", vec![8], vec![1.0; 8])
        .unwrap();
    w.insert(
        "backbone.layers.0.mixer.out_proj.weight",
        vec![4, 8],
        vec![0.1; 32],
    )
    .unwrap();
    w.insert("backbone.norm_f.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![4, 4], vec![0.25; 16])
        .unwrap();

    let engine = ArchForwardEngine::new(cfg, w);
    let logits = engine.forward_logits(&[0, 1, 2]).unwrap();
    assert_eq!(logits.len(), 12);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_forward_bert_bidirectional_and_embed_pooling() {
    let json = r#"{
        "model_type": "bert",
        "vocab_size": 6,
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2
    }"#;
    let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    cfg.pooling = PoolingKind::Mean;
    cfg.normalize_embeddings = true;

    let mut w = WeightStore::new();
    w.insert(
        "bert.embeddings.word_embeddings.weight",
        vec![6, 4],
        vec![
            1.0, 0.0, 0.0, 0.0, // 0
            0.0, 1.0, 0.0, 0.0, // 1
            0.0, 0.0, 1.0, 0.0, // 2
            0.0, 0.0, 0.0, 1.0, // 3
            0.5, 0.5, 0.0, 0.0, // 4
            0.0, 0.0, 0.5, 0.5, // 5
        ],
    )
    .unwrap();
    w.insert("bert.embeddings.LayerNorm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("bert.embeddings.LayerNorm.bias", vec![4], vec![0.0; 4])
        .unwrap();

    w.insert(
        "bert.encoder.layer.0.attention.self.query.weight",
        vec![4, 4],
        vec![0.2; 16],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.attention.self.key.weight",
        vec![4, 4],
        vec![0.2; 16],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.attention.self.value.weight",
        vec![4, 4],
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.attention.output.dense.weight",
        vec![4, 4],
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.attention.output.LayerNorm.weight",
        vec![4],
        vec![1.0; 4],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.attention.output.LayerNorm.bias",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.intermediate.dense.weight",
        vec![8, 4],
        vec![0.15; 32],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.output.dense.weight",
        vec![4, 8],
        vec![0.15; 32],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.output.LayerNorm.weight",
        vec![4],
        vec![1.0; 4],
    )
    .unwrap();
    w.insert(
        "bert.encoder.layer.0.output.LayerNorm.bias",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();

    // Verify bidirectional attention: changing token 1 MUST change token 0's CLS embedding!
    let mut cfg_cls = cfg.clone();
    cfg_cls.pooling = PoolingKind::Cls;
    cfg_cls.normalize_embeddings = false;
    let engine_cls = ArchForwardEngine::new(cfg_cls, w.clone());
    let cls_a = engine_cls.embed(&[0, 1]).unwrap();
    let cls_b = engine_cls.embed(&[0, 3]).unwrap();
    let diff: f32 = cls_a
        .iter()
        .zip(cls_b.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff > 1e-4,
        "BERT must be bidirectional (future tokens affect CLS)"
    );

    // Verify Mean pooling + L2 normalize
    let engine_mean = ArchForwardEngine::new(cfg, w);
    let emb = engine_mean.embed(&[0, 1, 2]).unwrap();
    assert_eq!(emb.len(), 4);
    let norm_sq: f32 = emb.iter().map(|&x| x * x).sum();
    assert!(
        (norm_sq - 1.0).abs() < 1e-5,
        "normalized embedding norm^2 = {norm_sq}"
    );
}

// ── 2025/2026 Architectures E2E Integration Tests ───────────────────────────

fn fill_det(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * scale)
        .collect()
}

fn insert_std_attn(
    w: &mut WeightStore,
    layer: usize,
    h: usize,
    q_out: usize,
    kv_out: usize,
    qk_norm_dim: Option<usize>,
) {
    let p = format!("model.layers.{layer}");
    w.insert(format!("{p}.input_layernorm.weight"), vec![h], vec![1.0; h])
        .unwrap();
    w.insert(
        format!("{p}.self_attn.q_proj.weight"),
        vec![q_out, h],
        fill_det(q_out * h, 0.05),
    )
    .unwrap();
    w.insert(
        format!("{p}.self_attn.k_proj.weight"),
        vec![kv_out, h],
        fill_det(kv_out * h, 0.05),
    )
    .unwrap();
    w.insert(
        format!("{p}.self_attn.v_proj.weight"),
        vec![kv_out, h],
        fill_det(kv_out * h, 0.05),
    )
    .unwrap();
    w.insert(
        format!("{p}.self_attn.o_proj.weight"),
        vec![h, q_out],
        fill_det(h * q_out, 0.05),
    )
    .unwrap();
    if let Some(nd) = qk_norm_dim {
        w.insert(
            format!("{p}.self_attn.q_norm.weight"),
            vec![nd],
            vec![1.0; nd],
        )
        .unwrap();
        w.insert(
            format!("{p}.self_attn.k_norm.weight"),
            vec![nd],
            vec![1.0; nd],
        )
        .unwrap();
    }
}

fn insert_gated_mlp(w: &mut WeightStore, layer: usize, h: usize, inter: usize) {
    let p = format!("model.layers.{layer}");
    w.insert(
        format!("{p}.post_attention_layernorm.weight"),
        vec![h],
        vec![1.0; h],
    )
    .unwrap();
    w.insert(
        format!("{p}.mlp.gate_proj.weight"),
        vec![inter, h],
        fill_det(inter * h, 0.06),
    )
    .unwrap();
    w.insert(
        format!("{p}.mlp.up_proj.weight"),
        vec![inter, h],
        fill_det(inter * h, 0.06),
    )
    .unwrap();
    w.insert(
        format!("{p}.mlp.down_proj.weight"),
        vec![h, inter],
        fill_det(h * inter, 0.06),
    )
    .unwrap();
}

fn insert_moe(
    w: &mut WeightStore,
    layer: usize,
    h: usize,
    inter: usize,
    n_experts: usize,
    shared_sub: Option<&str>,
) {
    let p = format!("model.layers.{layer}");
    w.insert(
        format!("{p}.post_attention_layernorm.weight"),
        vec![h],
        vec![1.0; h],
    )
    .unwrap();
    w.insert(
        format!("{p}.mlp.gate.weight"),
        vec![n_experts, h],
        fill_det(n_experts * h, 0.08),
    )
    .unwrap();
    for e in 0..n_experts {
        for proj in ["gate_proj", "up_proj"] {
            w.insert(
                format!("{p}.mlp.experts.{e}.{proj}.weight"),
                vec![inter, h],
                fill_det(inter * h, 0.05),
            )
            .unwrap();
        }
        w.insert(
            format!("{p}.mlp.experts.{e}.down_proj.weight"),
            vec![h, inter],
            fill_det(h * inter, 0.05),
        )
        .unwrap();
    }
    if let Some(sub) = shared_sub {
        for proj in ["gate_proj", "up_proj"] {
            w.insert(
                format!("{p}.mlp.{sub}.{proj}.weight"),
                vec![inter, h],
                fill_det(inter * h, 0.05),
            )
            .unwrap();
        }
        w.insert(
            format!("{p}.mlp.{sub}.down_proj.weight"),
            vec![h, inter],
            fill_det(h * inter, 0.05),
        )
        .unwrap();
    }
}

#[test]
fn test_e2e_bonsai_25_prism_hadamard_qwen35() {
    let json = r#"{
        "model_type": "prism_hadamard_qwen35",
        "vocab_size": 8,
        "text_config": {
            "model_type": "qwen3_8",
            "hidden_size": 4,
            "intermediate_size": 4,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2,
            "linear_key_head_dim": 2,
            "full_attention_interval": 2,
            "partial_rotary_factor": 0.5,
            "num_nextn_predict_layers": 1,
            "hadamard": { "block_size": 4, "apply_to_activations": true }
        }
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert_eq!(cfg.spec.norm, Norm::RmsNormZeroCentered);
    assert_eq!(cfg.spec.gate, Gate::OutputGate);
    assert!(cfg.spec.flags.contains(Flags::QK_NORM | Flags::MTP_HEADS));
    assert_eq!(
        cfg.spec.position,
        Position::RopePartial {
            theta: 1_000_000.0,
            dim: 2
        }
    );
    assert_eq!(
        cfg.spec.mixer_for_layer(0),
        Mixer::GatedDeltaNet {
            d_state: 2,
            channel_gate: false
        }
    );
    assert_eq!(cfg.spec.mixer_for_layer(1), Mixer::Sdpa);
    assert_eq!(
        cfg.hadamard,
        Some(HadamardConfig {
            block_size: 4,
            sign_flips: HashMap::new(),
            apply_to_activations: true,
        })
    );

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();

    // Layer 0: GatedDeltaNet (fused in_proj_qkvz + in_proj_ba + conv1d + norm + out_proj)
    w.insert(
        "model.layers.0.input_layernorm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.in_proj_qkvz.weight",
        vec![16, 4],
        fill_det(64, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.in_proj_ba.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.conv1d.weight",
        vec![12, 1, 2],
        vec![0.2; 24],
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.A_log",
        vec![2],
        vec![-0.5, -0.5],
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.dt_bias",
        vec![2],
        vec![0.1, 0.1],
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.norm.weight",
        vec![2],
        vec![1.0; 2],
    )
    .unwrap();
    w.insert(
        "model.layers.0.linear_attn.out_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    insert_gated_mlp(&mut w, 0, 4, 4);

    // Layer 1: SDPA with fused Q+OutputGate (q_proj [8, 4]) + QK norm (`attn_out` width = q_dim = 4)
    insert_std_attn(&mut w, 1, 4, 8, 4, Some(2));
    w.insert(
        "model.layers.1.self_attn.o_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    insert_gated_mlp(&mut w, 1, 4, 4);

    w.insert("model.norm.weight", vec![4], vec![0.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    // MTP depth 0
    w.insert("mtp.layers.0.enorm.weight", vec![4], vec![0.0; 4])
        .unwrap();
    w.insert("mtp.layers.0.hnorm.weight", vec![4], vec![0.0; 4])
        .unwrap();
    w.insert(
        "mtp.layers.0.eh_proj.weight",
        vec![4, 8],
        fill_det(32, 0.05),
    )
    .unwrap();
    w.insert(
        "mtp.layers.0.shared_head.norm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "mtp.layers.0.shared_head.head.weight",
        vec![8, 4],
        fill_det(32, 0.07),
    )
    .unwrap();

    let mut cfg_no_had = cfg.clone();
    cfg_no_had.hadamard = None;
    let logits_had = ArchForwardEngine::new(cfg.clone(), w.clone())
        .forward_logits(&[0, 1, 2])
        .unwrap();
    let logits_plain = ArchForwardEngine::new(cfg_no_had, w.clone())
        .forward_logits(&[0, 1, 2])
        .unwrap();
    assert_eq!(logits_had.len(), 24);
    assert!(logits_had.iter().all(|v| v.is_finite()));
    let had_diff: f32 = logits_had
        .iter()
        .zip(logits_plain.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        had_diff > 1e-4,
        "Hadamard activation transform must change logits"
    );

    let mtp = ArchForwardEngine::new(cfg, w)
        .forward_mtp_logits(&[0, 1, 2])
        .unwrap();
    assert_eq!(mtp.len(), 1);
    assert_eq!(mtp[0].len(), 24);
    assert!(mtp[0].iter().all(|v| v.is_finite()));
}

#[test]
fn test_e2e_inkling2_mini_loop_sconv_moe() {
    let json = r#"{
        "model_type": "inkling2_loop",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "sliding_window": 2,
        "local_layer_ids": [0, 1],
        "core_start": 1,
        "core_end": 2,
        "num_passes": 2,
        "gate_rank": 2,
        "is_varloop": true,
        "use_sconv": true,
        "sconv_kernel_size": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert_eq!(
        cfg.spec.mixer_for_layer(0),
        Mixer::SlidingWindow { window: 2 }
    );
    assert_eq!(
        cfg.spec.mixer_for_layer(1),
        Mixer::SlidingWindow { window: 2 }
    );
    assert_eq!(cfg.spec.mixer_for_layer(2), Mixer::Sdpa);
    assert!(matches!(
        cfg.spec.ffn,
        Ffn::MoeTopK {
            n_experts: 4,
            k: 2,
            ..
        }
    ));
    assert_eq!(
        cfg.loop_schedule,
        Some(LoopSchedule {
            core_start: 1,
            core_end: 2,
            num_passes: 2,
            gate_rank: 2,
            is_varloop: true,
        })
    );

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();
    for l in 0..3 {
        insert_std_attn(&mut w, l, 4, 4, 4, Some(2));
        w.insert(
            format!("model.layers.{l}.self_attn.k_sconv.weight"),
            vec![4, 1, 2],
            vec![0.4; 8],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.v_sconv.weight"),
            vec![4, 1, 2],
            vec![0.3; 8],
        )
        .unwrap();
        insert_moe(&mut w, l, 4, 4, 4, None);
    }
    w.insert(
        "model.layers.1.mlp.loop_gate_a.weight",
        vec![2, 4],
        fill_det(8, 0.1),
    )
    .unwrap();
    w.insert(
        "model.layers.1.mlp.loop_gate_b.weight",
        vec![4, 2],
        fill_det(8, 0.1),
    )
    .unwrap();
    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    let mut cfg_1pass = cfg.clone();
    if let Some(ls) = cfg_1pass.loop_schedule.as_mut() {
        ls.num_passes = 1;
    }
    let logits_2 = ArchForwardEngine::new(cfg, w.clone())
        .forward_logits(&[0, 1, 2])
        .unwrap();
    let logits_1 = ArchForwardEngine::new(cfg_1pass, w)
        .forward_logits(&[0, 1, 2])
        .unwrap();
    assert_eq!(logits_2.len(), 24);
    assert!(logits_2.iter().all(|v| v.is_finite()));
    let loop_diff: f32 = logits_2
        .iter()
        .zip(logits_1.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(loop_diff > 1e-4, "2-pass loop must differ from 1-pass");
}

#[test]
fn test_e2e_gemma4_ple_kv_share_k_eq_v_global_hd_prope() {
    let json = r#"{
        "model_type": "gemma4",
        "vocab_size": 8,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 4,
            "intermediate_size": 4,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "global_head_dim": 4,
            "sliding_window": 2,
            "sliding_window_pattern": 2,
            "attention_k_eq_v": true,
            "num_kv_shared_layers": 1,
            "hidden_size_per_layer_input": 2,
            "rope_local_base_freq": 10000.0,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.5
        }
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert_eq!(cfg.spec.norm_place, NormPlace::Sandwich);
    assert_eq!(cfg.spec.ffn, Ffn::GeGlu);
    assert!(cfg
        .spec
        .flags
        .contains(Flags::QK_NORM | Flags::TIED_EMBEDDINGS));
    assert_eq!(
        cfg.spec.position,
        Position::RopePartial {
            theta: 1_000_000.0,
            dim: 2
        }
    );
    assert_eq!(cfg.global_head_dim, Some(4));
    assert!(cfg.attention_k_eq_v);
    assert_eq!(cfg.num_kv_shared_layers, 1);

    let mut w = WeightStore::new();
    // Tied embeddings (no lm_head.weight) + shared PLE table [vocab, num_layers * ple_dim]
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();
    w.insert(
        "model.embed_tokens_per_layer.weight",
        vec![8, 6],
        fill_det(48, 0.1),
    )
    .unwrap();

    // Layer 0: sliding (head_dim=2, n_kv=1 => k_proj [2, 4]), k_eq_v (no v_proj)
    w.insert(
        "model.layers.0.input_layernorm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.q_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.k_proj.weight",
        vec![2, 4],
        fill_det(8, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.o_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.q_norm.weight",
        vec![2],
        vec![0.0; 2],
    )
    .unwrap();
    w.insert(
        "model.layers.0.self_attn.k_norm.weight",
        vec![2],
        vec![0.0; 2],
    )
    .unwrap();
    insert_gated_mlp(&mut w, 0, 4, 4);

    // Layer 1: global (global_head_dim=4 => q_proj [8, 4], k_proj [4, 4], o_proj [4, 8])
    w.insert(
        "model.layers.1.input_layernorm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.1.self_attn.q_proj.weight",
        vec![8, 4],
        fill_det(32, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.1.self_attn.k_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.1.self_attn.o_proj.weight",
        vec![4, 8],
        fill_det(32, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.1.self_attn.q_norm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.1.self_attn.k_norm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    insert_gated_mlp(&mut w, 1, 4, 4);

    // Layer 2: sliding, shares KV from layer 0 (no k_proj/v_proj!)
    w.insert(
        "model.layers.2.input_layernorm.weight",
        vec![4],
        vec![0.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.2.self_attn.q_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.2.self_attn.o_proj.weight",
        vec![4, 4],
        fill_det(16, 0.05),
    )
    .unwrap();
    w.insert(
        "model.layers.2.self_attn.q_norm.weight",
        vec![2],
        vec![0.0; 2],
    )
    .unwrap();
    insert_gated_mlp(&mut w, 2, 4, 4);

    for l in 0..3 {
        w.insert(
            format!("model.layers.{l}.pre_feedforward_layernorm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.post_feedforward_layernorm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.per_layer_input_gate.weight"),
            vec![2, 4],
            fill_det(8, 0.1),
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.per_layer_projection.weight"),
            vec![4, 2],
            fill_det(8, 0.1),
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.post_per_layer_input_norm.weight"),
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
    }
    w.insert("model.norm.weight", vec![4], vec![0.0; 4])
        .unwrap();

    let logits = ArchForwardEngine::new(cfg, w)
        .forward_logits(&[0, 1, 2, 3])
        .unwrap();
    assert_eq!(logits.len(), 32);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_e2e_llama4_chunk_nope_temp_tuning() {
    let json = r#"{
        "model_type": "llama4",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "attention_chunk_size": 2,
        "no_rope_layers": [0, 1],
        "attn_temperature_tuning": true,
        "attn_scale": 0.2,
        "floor_scale": 2.0,
        "use_qk_norm": true,
        "num_local_experts": 2,
        "num_experts_per_tok": 1
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert!(cfg.spec.flags.contains(Flags::QK_NORM));
    assert!(matches!(
        cfg.spec.ffn,
        Ffn::MoeShared {
            n_routed: 2,
            n_shared: 1,
            k: 1,
            ..
        }
    ));
    assert_eq!(cfg.attention_chunk_size, Some(2));
    assert_eq!(cfg.no_rope_layers, vec![true, false]);
    assert_eq!(cfg.attn_temperature_tuning, Some((0.2, 2.0)));

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();
    for l in 0..2 {
        insert_std_attn(&mut w, l, 4, 4, 4, Some(2));
        insert_moe(&mut w, l, 4, 4, 2, Some("shared_expert"));
    }
    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    let mut cfg_unchunked = cfg.clone();
    cfg_unchunked.attention_chunk_size = None;
    let logits_chunked = ArchForwardEngine::new(cfg, w.clone())
        .forward_logits(&[0, 1, 2, 3])
        .unwrap();
    let logits_full = ArchForwardEngine::new(cfg_unchunked, w)
        .forward_logits(&[0, 1, 2, 3])
        .unwrap();
    assert_eq!(logits_chunked.len(), 32);
    assert!(logits_chunked.iter().all(|v| v.is_finite()));
    let chunk_diff: f32 = logits_chunked
        .iter()
        .zip(logits_full.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        chunk_diff > 1e-4,
        "chunked attention must affect logits at seq_len=4"
    );
}

#[test]
fn test_e2e_gpt_oss_sinks_swiglu_limit_moe() {
    let json = r#"{
        "model_type": "gpt_oss",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "sliding_window": 2,
        "swiglu_limit": 0.25,
        "num_local_experts": 2,
        "num_experts_per_tok": 1
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert_eq!(
        cfg.spec.mixer_for_layer(0),
        Mixer::SlidingWindow { window: 2 }
    );
    assert_eq!(cfg.spec.mixer_for_layer(1), Mixer::Sdpa);
    assert_eq!(cfg.swiglu_limit, Some(0.25));
    assert!(matches!(
        cfg.spec.ffn,
        Ffn::MoeTopK {
            n_experts: 2,
            k: 1,
            ..
        }
    ));

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.1))
        .unwrap();
    for l in 0..2 {
        insert_std_attn(&mut w, l, 4, 4, 4, None);
        insert_moe(&mut w, l, 4, 4, 2, None);
    }
    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();

    let logits_no_sink = ArchForwardEngine::new(cfg.clone(), w.clone())
        .forward_logits(&[0, 1, 2])
        .unwrap();
    w.insert("model.layers.0.self_attn.sinks", vec![2], vec![2.5, -1.5])
        .unwrap();
    w.insert("model.layers.1.self_attn.sinks", vec![2], vec![1.5, 0.5])
        .unwrap();
    let logits_sink = ArchForwardEngine::new(cfg, w)
        .forward_logits(&[0, 1, 2])
        .unwrap();

    assert_eq!(logits_sink.len(), 24);
    assert!(logits_sink.iter().all(|v| v.is_finite()));
    let sink_diff: f32 = logits_sink
        .iter()
        .zip(logits_no_sink.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        sink_diff > 1e-4,
        "learned attention sinks must affect logits"
    );
}

#[test]
fn test_e2e_glm5_learned_sparse_first_k_dense_moe_shared() {
    let json = r#"{
        "model_type": "glm_moe_dsa",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "kv_lora_rank": 2,
        "index_head_dim": 2,
        "index_topk": 2,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sigmoid"
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert_eq!(
        cfg.spec.mixer,
        Mixer::LearnedSparse {
            indexer_dim: 2,
            top_k: 2
        }
    );
    assert_eq!(cfg.spec.kv_sharing, KvSharing::Latent(2));
    assert_eq!(cfg.first_k_dense_replace, 1);
    assert_eq!(
        cfg.spec.ffn,
        Ffn::MoeShared {
            n_routed: 4,
            n_shared: 1,
            k: 2,
            router: Router::SigmoidBias,
        }
    );

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();
    for l in 0..2 {
        insert_std_attn(&mut w, l, 4, 4, 4, None);
        w.insert(
            format!("model.layers.{l}.self_attn.indexer.q_proj.weight"),
            vec![4, 4],
            fill_det(16, 0.07),
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.indexer.k_proj.weight"),
            vec![4, 4],
            fill_det(16, 0.07),
        )
        .unwrap();
        w.insert(
            format!("model.layers.{l}.self_attn.indexer.weights_proj.weight"),
            vec![2, 4],
            fill_det(8, 0.1),
        )
        .unwrap();
    }
    // Layer 0 dense due to first_k_dense_replace=1; layer 1 MoeShared with e_score_correction_bias
    insert_gated_mlp(&mut w, 0, 4, 4);
    insert_moe(&mut w, 1, 4, 4, 4, Some("shared_experts"));
    w.insert(
        "model.layers.1.mlp.gate.e_score_correction_bias",
        vec![4],
        vec![0.1, -0.1, 0.05, 0.0],
    )
    .unwrap();
    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    // seq_len=4 > index_topk=2 exercises real top-k selection
    let logits = ArchForwardEngine::new(cfg, w)
        .forward_logits(&[0, 1, 2, 3])
        .unwrap();
    assert_eq!(logits.len(), 32);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_e2e_lfm2_short_conv_sdpa_qk_norm() {
    let json = r#"{
        "model_type": "lfm2",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "conv_L_cache": 3,
        "layer_types": ["conv", "full_attention"]
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert!(cfg.spec.flags.contains(Flags::QK_NORM));
    assert_eq!(cfg.spec.mixer_for_layer(0), Mixer::ShortConv { kernel: 3 });
    assert_eq!(cfg.spec.mixer_for_layer(1), Mixer::Sdpa);

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();
    // Layer 0: ShortConv gated conv
    w.insert(
        "model.layers.0.input_layernorm.weight",
        vec![4],
        vec![1.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.0.conv.in_proj.weight",
        vec![12, 4],
        fill_det(48, 0.06),
    )
    .unwrap();
    w.insert(
        "model.layers.0.conv.conv.weight",
        vec![4, 1, 3],
        vec![0.2; 12],
    )
    .unwrap();
    w.insert(
        "model.layers.0.conv.out_proj.weight",
        vec![4, 4],
        fill_det(16, 0.06),
    )
    .unwrap();
    insert_gated_mlp(&mut w, 0, 4, 4);

    // Layer 1: SDPA + QK_NORM
    insert_std_attn(&mut w, 1, 4, 4, 4, Some(2));
    insert_gated_mlp(&mut w, 1, 4, 4);

    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    let logits = ArchForwardEngine::new(cfg, w)
        .forward_logits(&[0, 1, 2])
        .unwrap();
    assert_eq!(logits.len(), 24);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_e2e_nemotron_h_hybrid_override_pattern_relu2() {
    let json = r#"{
        "model_type": "nemotron_h",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "hidden_act": "relu2",
        "hybrid_override_pattern": "M*-",
        "ssm_state_size": 2,
        "conv_kernel": 2,
        "n_groups": 1
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert_eq!(cfg.spec.ffn, Ffn::Relu2);
    assert_eq!(
        cfg.spec.mixer_for_layer(0),
        Mixer::Mamba2 {
            d_state: 2,
            d_conv: 2,
            n_groups: 1
        }
    );
    assert_eq!(cfg.spec.mixer_for_layer(1), Mixer::Sdpa);
    assert_eq!(cfg.ffn_only_layers, vec![false, false, true]);

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();

    // Layer 0: Mamba2 (num_heads=2, head_dim=4 => d_inner=8, bc_dim=2, conv_dim=12, proj=22)
    w.insert(
        "model.layers.0.input_layernorm.weight",
        vec![4],
        vec![1.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.0.mixer.in_proj.weight",
        vec![22, 4],
        fill_det(88, 0.04),
    )
    .unwrap();
    w.insert(
        "model.layers.0.mixer.conv1d.weight",
        vec![12, 1, 2],
        vec![0.2; 24],
    )
    .unwrap();
    w.insert("model.layers.0.mixer.A_log", vec![2], vec![-1.0, -1.0])
        .unwrap();
    w.insert("model.layers.0.mixer.dt_bias", vec![2], vec![0.1, 0.1])
        .unwrap();
    w.insert("model.layers.0.mixer.D", vec![2], vec![1.0, 1.0])
        .unwrap();
    w.insert("model.layers.0.mixer.norm.weight", vec![8], vec![1.0; 8])
        .unwrap();
    w.insert(
        "model.layers.0.mixer.out_proj.weight",
        vec![4, 8],
        fill_det(32, 0.05),
    )
    .unwrap();

    // Layer 1: SDPA-only ('*')
    insert_std_attn(&mut w, 1, 4, 4, 4, None);

    // Layer 2: Relu2 FFN-only ('-')
    w.insert(
        "model.layers.2.post_attention_layernorm.weight",
        vec![4],
        vec![1.0; 4],
    )
    .unwrap();
    w.insert(
        "model.layers.2.mlp.up_proj.weight",
        vec![4, 4],
        fill_det(16, 0.08),
    )
    .unwrap();
    w.insert(
        "model.layers.2.mlp.down_proj.weight",
        vec![4, 4],
        fill_det(16, 0.08),
    )
    .unwrap();

    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    let logits = ArchForwardEngine::new(cfg, w)
        .forward_logits(&[0, 1, 2])
        .unwrap();
    assert_eq!(logits.len(), 24);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_e2e_minimax_m2_lightning_sdpa_hybrid() {
    let json = r#"{
        "model_type": "minimax_m2",
        "vocab_size": 8,
        "hidden_size": 4,
        "intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "layer_types": ["lightning_attention", "full_attention"]
    }"#;
    let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
    assert!(cfg.spec.flags.contains(Flags::QK_NORM));
    assert_eq!(
        cfg.spec.mixer_for_layer(0),
        Mixer::LightningAttn {
            decay: DecayKind::HeadWise
        }
    );
    assert_eq!(cfg.spec.mixer_for_layer(1), Mixer::Sdpa);

    let mut w = WeightStore::new();
    w.insert("model.embed_tokens.weight", vec![8, 4], fill_det(32, 0.08))
        .unwrap();
    for l in 0..2 {
        insert_std_attn(&mut w, l, 4, 4, 4, Some(2));
        insert_gated_mlp(&mut w, l, 4, 4);
    }
    w.insert("model.norm.weight", vec![4], vec![1.0; 4])
        .unwrap();
    w.insert("lm_head.weight", vec![8, 4], fill_det(32, 0.07))
        .unwrap();

    let logits = ArchForwardEngine::new(cfg, w)
        .forward_logits(&[0, 1, 2])
        .unwrap();
    assert_eq!(logits.len(), 24);
    assert!(logits.iter().all(|v| v.is_finite()));
}
