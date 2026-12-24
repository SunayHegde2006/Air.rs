use air_core::arch::primitives::ArchSpec;
use air_core::model::gguf_parser::{GgufFile, GgufTensorInfo, GGUF_MAGIC};
use air_core::model::modelfile::Modelfile;
use air_core::model::safetensors::parse_safetensors;
use air_core::ops::forward::ForwardConfig;
use air_core::ops::hadamard::{hadamard_transform, HadamardConfig};
use air_core::ops::math::{rms_norm, softmax};
use air_core::ops::tensor::Tensor;
use air_core::text::chat_template::{ChatMessage, ChatTemplateFormatter};
use air_core::text::stop_seq::StopSequenceMatcher;
use air_core::tokenizer::{BpeTokenizer, SentencePieceTokenizer, TiktokenTokenizer, Tokenizer};
use air_core::types::{DType, Shape, TokenId};
use std::collections::HashMap;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const TOTAL_ITERATIONS: usize = 10_000;
const PER_CASE_TIMEOUT: Duration = Duration::from_secs(10);

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_u8());
        }
        out
    }

    fn next_utf8(&mut self, max_chars: usize) -> String {
        const POOL: &[char] = &[
            'a',
            'b',
            ' ',
            '\n',
            '\t',
            '{',
            '}',
            '[',
            ']',
            '"',
            ':',
            ',',
            '\\',
            '/',
            '0',
            '9',
            '-',
            '.',
            '<',
            '>',
            '|',
            '\u{2581}',
            '\u{0120}',
            '\u{00E9}',
            '\u{4E2D}',
            '\u{1F680}',
            '\u{200D}',
            '\u{0301}',
            '\0',
        ];
        let len = self.next_usize(max_chars + 1);
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            if self.next_usize(4) == 0 {
                let b = (self.next_u8() & 0x7F) as char;
                s.push(b);
            } else {
                s.push(POOL[self.next_usize(POOL.len())]);
            }
        }
        s
    }
}

struct TempScratch {
    gguf_path: PathBuf,
    st_path: PathBuf,
}

impl TempScratch {
    fn new() -> Self {
        let base = std::env::temp_dir().join(format!("air_core_fuzz_{}", std::process::id()));
        fs::create_dir_all(&base).expect("create fuzz scratch dir");
        Self {
            gguf_path: base.join("fuzz.gguf"),
            st_path: base.join("fuzz.safetensors"),
        }
    }
}

impl Drop for TempScratch {
    fn drop(&mut self) {
        if let Some(dir) = self.gguf_path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_fuzzed_gguf_bytes(
    rng: &mut SplitMix64,
    dtype_id: Option<u32>,
    elem_count: Option<u64>,
) -> Vec<u8> {
    let mode = rng.next_usize(5);
    if mode == 0 && dtype_id.is_none() {
        return rng.next_bytes(512);
    }

    let mut buf = Vec::with_capacity(512);
    let magic = if mode == 1 && dtype_id.is_none() {
        rng.next_u32()
    } else {
        GGUF_MAGIC
    };
    let version = if dtype_id.is_some() {
        3
    } else {
        rng.next_usize(6) as u32
    };
    buf.extend_from_slice(&magic.to_le_bytes());
    buf.extend_from_slice(&version.to_le_bytes());

    if dtype_id.is_none() && mode == 2 {
        // Adversarial counts and truncated payloads
        let tensor_count = match rng.next_usize(4) {
            0 => u64::MAX,
            1 => 1_000_001,
            2 => rng.next_u64() % 16,
            _ => 1,
        };
        let kv_count = match rng.next_usize(4) {
            0 => u64::MAX,
            1 => 1_000_001,
            2 => rng.next_u64() % 16,
            _ => 1,
        };
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf.extend_from_slice(&rng.next_bytes(256));
        return buf;
    }

    // Structured GGUF with 1 tensor and 1 KV
    let n_kv = if dtype_id.is_none() && rng.next_usize(3) == 0 {
        2u64
    } else {
        1u64
    };
    buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
    buf.extend_from_slice(&n_kv.to_le_bytes()); // kv_count

    // KV 0: alignment (power of 2 when testing payloads, fuzzed otherwise)
    push_gguf_str(&mut buf, "general.alignment");
    buf.extend_from_slice(&4u32.to_le_bytes()); // Uint32
    let alignment = if dtype_id.is_some() {
        32u32
    } else {
        match rng.next_usize(5) {
            0 => 0,
            1 => 3,
            2 => 17,
            3 => 64,
            _ => 32,
        }
    };
    buf.extend_from_slice(&alignment.to_le_bytes());

    if n_kv == 2 {
        push_gguf_str(&mut buf, "fuzz.kv");
        let vtype = (rng.next_u32()) % 18;
        buf.extend_from_slice(&vtype.to_le_bytes());
        buf.extend_from_slice(&rng.next_bytes(48));
    }

    let ty = dtype_id.unwrap_or_else(|| rng.next_u32() % 44);
    let count = elem_count.unwrap_or_else(|| match rng.next_usize(5) {
        0 => 0,
        1 => 32,
        2 => 31,
        3 => u64::MAX,
        _ => 4,
    });
    let payload_len = rng.next_usize(320).max(68);
    let payload = rng.next_bytes(payload_len);

    push_gguf_str(&mut buf, "fuzz_t");
    let n_dims = if dtype_id.is_some() {
        1u32
    } else {
        (rng.next_u32()) % 20
    };
    buf.extend_from_slice(&n_dims.to_le_bytes());
    for d in 0..n_dims {
        let dim_val = if d == 0 {
            count
        } else {
            (rng.next_u64() % 8).max(1)
        };
        buf.extend_from_slice(&dim_val.to_le_bytes());
    }
    buf.extend_from_slice(&ty.to_le_bytes());
    let off = if dtype_id.is_some() {
        0u64
    } else if rng.next_usize(4) == 0 {
        u64::MAX - 4
    } else {
        rng.next_u64() % 64
    };
    buf.extend_from_slice(&off.to_le_bytes());

    let align_usize = if alignment.is_power_of_two() && alignment > 0 && alignment <= 128 {
        alignment as usize
    } else {
        32
    };
    while !buf.len().is_multiple_of(align_usize) {
        buf.push(0);
    }
    buf.extend_from_slice(&payload);
    buf
}

fn fuzz_gguf_header(rng: &mut SplitMix64, scratch: &TempScratch) {
    let bytes = build_fuzzed_gguf_bytes(rng, None, None);
    fs::write(&scratch.gguf_path, &bytes).expect("write fuzzed gguf");
    if let Ok(gf) = GgufFile::open(&scratch.gguf_path) {
        for name in gf.tensors.keys() {
            let _ = gf.read_tensor_bytes(name);
            let _ = gf.read_tensor_f32(name);
        }
    }
}

fn build_fuzzed_safetensors(rng: &mut SplitMix64) -> Vec<u8> {
    if rng.next_usize(4) == 0 {
        return rng.next_bytes(256);
    }
    let dtype = match rng.next_usize(11) {
        0 => "F32",
        1 => "F16",
        2 => "BF16",
        3 => "I32",
        4 => "I16",
        5 => "I8",
        6 => "U8",
        7 => "BOOL",
        8 => "F8_E4M3",
        9 => "F8_E5M2",
        _ => "BAD_DTYPE",
    };
    let shape_str = match rng.next_usize(7) {
        0 => "[4]".to_string(),
        1 => "[2, 2]".to_string(),
        2 => "[3]".to_string(),
        3 => "[1, 3]".to_string(),
        4 => "[18446744073709551615, 2]".to_string(),
        5 => "[-1, 4]".to_string(),
        _ => "[0, 1024]".to_string(),
    };
    let end_off = match rng.next_usize(7) {
        0 => 16u64,
        1 => 8u64,
        2 => 4u64,
        3 => 3u64,
        4 => 1u64,
        5 => 0u64,
        _ => u64::MAX,
    };
    let header = format!(
        "{{\"w\":{{\"dtype\":\"{dtype}\",\"shape\":{shape_str},\"data_offsets\":[0,{end_off}]}}}}"
    );
    let hdr_bytes = header.as_bytes();
    let declared_len = match rng.next_usize(5) {
        0 => u64::MAX,
        1 => 100_000_001,
        2 => (hdr_bytes.len() as u64).saturating_add(50),
        _ => hdr_bytes.len() as u64,
    };
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + 32);
    out.extend_from_slice(&declared_len.to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(&rng.next_bytes(32));
    out
}

fn fuzz_tensor_shape(rng: &mut SplitMix64, scratch: &TempScratch) {
    const DTYPES: &[DType] = &[
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I32,
        DType::I16,
        DType::I8,
        DType::U8,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q8_0,
        DType::Q2_K,
        DType::Q3_K_S,
        DType::Q3_K_M,
        DType::Q3_K_L,
        DType::Q4_K_S,
        DType::Q4_K_M,
        DType::Q4_K_L,
        DType::Q5_K_S,
        DType::Q5_K_M,
        DType::Q5_K_L,
        DType::Q6_K,
        DType::Q8_K,
        DType::IQ1_S,
        DType::IQ2_XXS,
        DType::IQ3_XXS,
        DType::IQ4_XS,
        DType::IQ4_NL,
        DType::Q1_0,
        DType::Q1_0_g128,
        DType::PTQ1_0,
        DType::PQ2_0,
        DType::NVFP4,
        DType::MXFP4,
        DType::MXFP6,
        DType::MXFP8,
        DType::FP8_E4M3,
        DType::FP8_E5M2,
        DType::BitNetB158,
        DType::Ternary,
        DType::NF4,
    ];

    let n_dims = rng.next_usize(20);
    let mut dims_u64 = Vec::with_capacity(n_dims);
    for _ in 0..n_dims {
        let d = match rng.next_usize(6) {
            0 => 0,
            1 => 1,
            2 => 31,
            3 => 32,
            4 => u64::MAX,
            _ => (rng.next_u64() % 4096) + 1,
        };
        dims_u64.push(d);
    }
    let info = GgufTensorInfo {
        name: "fuzz_shape".to_string(),
        dimensions: dims_u64,
        tensor_type: DTYPES[rng.next_usize(DTYPES.len())],
        offset: rng.next_u64(),
    };
    let _ = info.num_elements();
    let _ = info.byte_size();

    let st_bytes = build_fuzzed_safetensors(rng);
    fs::write(&scratch.st_path, &st_bytes).expect("write fuzzed safetensors");
    if let Ok(model) = parse_safetensors(&scratch.st_path) {
        for t in &model.tensors {
            let _ = t.read_f32_vec();
        }
    }

    // Bounded tensor + math kernels with NaN/Inf/denormal/empty inputs
    let len = rng.next_usize(17);
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = rng.next_u32();
        vals.push(f32::from_bits(bits));
    }
    let tensor = Tensor::from_f32_slice(Shape::new(vec![1, len]), &vals);
    let _ = tensor.shape();
    let _ = tensor.dtype();
    if tensor
        .data_bytes()
        .as_ptr()
        .align_offset(std::mem::align_of::<f32>())
        == 0
    {
        let _ = tensor.as_f32_slice();
    }
    let mut soft = vals.clone();
    softmax(&mut soft);
    if len > 0 {
        let weight = vec![1.0f32; len];
        let mut out = vec![0.0f32; len];
        let eps = f32::from_bits(rng.next_u32());
        rms_norm(&vals, &weight, &mut out, eps);
    }
}

fn fuzz_quant_block(rng: &mut SplitMix64, scratch: &TempScratch) {
    // Canonical GGUF type ids: F32/F16/BF16/I8..F64, Q4_0..Q8_0, Q2_K..Q8_K, IQ1_S..IQ4_NL/IQ1_M, TQ1_0/TQ2_0, MXFP4, PrismML Q1_0_g128/PQ2_0/PTQ1_0, invalid
    const TYPE_IDS: &[u32] = &[
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 25, 26, 27, 28, 29,
        30, 34, 35, 39, 41, 42, 142, 143, 99,
    ];
    let ty = TYPE_IDS[rng.next_usize(TYPE_IDS.len())];
    let elem_count = match rng.next_usize(8) {
        0 => 32,
        1 => 64,
        2 => 31, // misaligned for block size 32
        3 => 128,
        4 => 127, // misaligned for block size 128
        5 => 4,
        6 => 0,
        _ => 256,
    };

    let bytes = build_fuzzed_gguf_bytes(rng, Some(ty), Some(elem_count));
    fs::write(&scratch.gguf_path, &bytes).expect("write fuzzed quant gguf");
    if let Ok(gf) = GgufFile::open(&scratch.gguf_path) {
        for name in gf.tensors.keys() {
            let _ = gf.read_tensor_f32(name);
        }
    }
}

fn fuzz_arch_spec(rng: &mut SplitMix64, _scratch: &TempScratch) {
    const MODEL_TYPES: &[&str] = &[
        "llama",
        "llama4",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma4",
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_8",
        "qwen3_vl",
        "qwen2_5_vl",
        "qwen3",
        "bonsai",
        "prism_hadamard_qwen35",
        "inkling2",
        "inkling2_loop",
        "gpt_oss",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "glm4_moe",
        "glm_moe_dsa",
        "kimi_k2",
        "lfm2",
        "lfm2_moe",
        "nemotron_h",
        "granite_moe_hybrid",
        "minimax_m2",
        "mistral3",
        "cohere2",
        "exaone4",
        "olmo2",
        "olmo3",
        "phi4",
        "mamba2",
        "bert",
        "roberta",
        "gpt2",
        "mpt",
        "falcon",
        "unknown_arch_xyz",
    ];

    let (json_str, fc_json_str) = match rng.next_usize(4) {
        0 => {
            let s = rng.next_utf8(128);
            (s.clone(), s)
        }
        1 => {
            let scalar = match rng.next_usize(4) {
                0 => "null",
                1 => "[]",
                2 => "42",
                _ => "\"llama\"",
            };
            (scalar.to_string(), scalar.to_string())
        }
        _ => {
            let mt = MODEL_TYPES[rng.next_usize(MODEL_TYPES.len())];
            let hs = match rng.next_usize(4) {
                0 => 0u64,
                1 => 64,
                2 => 4096,
                _ => u64::MAX,
            };
            let bounded_hs = match rng.next_usize(3) {
                0 => 0u64,
                1 => 64,
                _ => 256,
            };
            let heads = match rng.next_usize(4) {
                0 => 0u64,
                1 => 1,
                2 => 4,
                _ => 32,
            };
            let kv_heads = match rng.next_usize(4) {
                0 => 0u64,
                1 => 1,
                2 => 2,
                _ => 64,
            };
            let n_layers = rng.next_usize(12);
            let sw = rng.next_usize(128);
            let sw_pat = rng.next_usize(8);
            let rope_kind = match rng.next_usize(4) {
                0 => "yarn",
                1 => "longrope",
                2 => "dynamic",
                _ => "default",
            };
            let layer_types_json = match rng.next_usize(4) {
                0 => "[\"linear_attention\",\"sliding_attention\",\"full_attention\",\"conv\",\"mamba2\",\"lightning\",\"sparse\",\"rwkv\",\"bad_type\",null,123]".to_string(),
                1 => "[]".to_string(),
                2 => "\"malformed_string\"".to_string(),
                _ => "null".to_string(),
            };
            let hybrid_pat_json = match rng.next_usize(4) {
                0 => "\"M*-E?\"".to_string(),
                1 => "\"\"".to_string(),
                2 => "123".to_string(),
                _ => format!("{:?}", rng.next_utf8(16)),
            };
            let no_rope_json = match rng.next_usize(4) {
                0 => "[1,0,true,false,\"bad\",-1]".to_string(),
                1 => "[]".to_string(),
                2 => "42".to_string(),
                _ => "null".to_string(),
            };
            let loop_cfg_json = match rng.next_usize(4) {
                0 => format!(
                    "{{\"core_start\":{},\"core_end\":{},\"num_passes\":{},\"gate_rank\":{},\"is_varloop\":{}}}",
                    rng.next_usize(8),
                    rng.next_usize(16),
                    rng.next_usize(6),
                    rng.next_usize(32),
                    rng.next_usize(2) == 0
                ),
                1 => "{\"core_start\":\"bad\",\"num_passes\":null}".to_string(),
                2 => "[]".to_string(),
                _ => "null".to_string(),
            };
            let core_fields = format!(
                "\"model_type\":\"{mt}\",\"num_hidden_layers\":{n_layers},\
                 \"num_attention_heads\":{heads},\"num_key_value_heads\":{kv_heads},\
                 \"sliding_window\":{sw},\"sliding_window_pattern\":{sw_pat},\
                 \"full_attention_interval\":{sw_pat},\"kv_lora_rank\":{sw},\
                 \"qk_rope_head_dim\":{sw_pat},\"n_routed_experts\":{sw_pat},\
                 \"n_group\":{sw_pat},\"topk_group\":{heads},\
                 \"partial_rotary_factor\":0.25,\"rope_theta\":10000.0,\
                 \"layer_types\":{layer_types_json},\
                 \"hybrid_override_pattern\":{hybrid_pat_json},\
                 \"no_rope_layers\":{no_rope_json},\
                 \"loop_config\":{loop_cfg_json},\
                 \"rope_scaling\":{{\"rope_type\":\"{rope_kind}\",\"factor\":2.0,\
                 \"mrope_section\":[16,24,24]}}"
            );
            let mut wrap_text_config = |inner: &str| -> String {
                match rng.next_usize(4) {
                    0 => format!("{{\"model_type\":\"{mt}\",\"text_config\":{{{inner}}}}}"),
                    1 => format!("{{\"model_type\":\"{mt}\",\"text_config\":{{\"text_config\":{{{inner}}}}}}}"),
                    2 => format!("{{{inner},\"text_config\":[1,2,3]}}"),
                    _ => format!("{{{inner}}}"),
                }
            };
            let fc_inner = format!(
                "{core_fields},\"hidden_size\":{bounded_hs},\"intermediate_size\":{}",
                bounded_hs * 2
            );
            let fc_json = wrap_text_config(&fc_inner);
            let spec_inner = format!("{core_fields},\"hidden_size\":{hs}");
            (wrap_text_config(&spec_inner), fc_json)
        }
    };

    if let Ok(spec) = ArchSpec::from_hf_config_json(&json_str) {
        for &layer in &[0usize, 1, 5, 6, usize::MAX] {
            let _ = spec.mixer_for_layer(layer);
        }
    }
    let _ = ArchSpec::parse_loop_schedule(&json_str);
    let _ = ForwardConfig::from_hf_config_json(&fc_json_str);

    // HadamardConfig JSON + Walsh-Hadamard transform on empty / non-pow2 / zero-block inputs
    let hadamard_json = match rng.next_usize(4) {
        0 => rng.next_utf8(96),
        1 => "   ".to_string(),
        2 => format!(
            "{{\"block_size\":{},\"apply_to_activations\":{},\"sign_flips\":{{\"q\":[1.0,-1.0]}}}}",
            match rng.next_usize(4) {
                0 => 0,
                1 => 3,
                2 => 128,
                _ => usize::MAX,
            },
            rng.next_usize(2) == 0
        ),
        _ => "{\"block_size\":\"bad\",\"sign_flips\":123}".to_string(),
    };
    let _ = HadamardConfig::from_json_str(&hadamard_json);

    const HADAMARD_LENS: &[usize] = &[0, 1, 3, 5, 7, 13, 16, 129];
    const HADAMARD_BLOCKS: &[usize] = &[0, 1, 3, 64, 128, usize::MAX];
    let h_len = HADAMARD_LENS[rng.next_usize(HADAMARD_LENS.len())];
    let h_bs = HADAMARD_BLOCKS[rng.next_usize(HADAMARD_BLOCKS.len())];
    let mut h_data: Vec<f32> = (0..h_len).map(|_| f32::from_bits(rng.next_u32())).collect();
    let signs_opt: Option<&[f32]> = match rng.next_usize(4) {
        0 => None,
        1 => Some(&[]),
        2 => Some(&[1.0, -1.0, 0.0]),
        _ => Some(&[f32::NAN, f32::INFINITY]),
    };
    hadamard_transform(&mut h_data, h_bs, signs_opt);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonFsmState {
    Start,
    InObjectKeyOrEnd,
    ExpectColon,
    ExpectValue,
    InString,
    InStringEscape,
    AfterValue,
    Accept,
    Reject,
}

fn step_json_fsm(state: JsonFsmState, depth: &mut usize, b: u8) -> JsonFsmState {
    match state {
        JsonFsmState::Reject | JsonFsmState::Accept => state,
        JsonFsmState::Start => match b {
            b' ' | b'\t' | b'\n' | b'\r' => JsonFsmState::Start,
            b'{' => {
                *depth = depth.saturating_add(1);
                JsonFsmState::InObjectKeyOrEnd
            }
            _ => JsonFsmState::Reject,
        },
        JsonFsmState::InObjectKeyOrEnd => match b {
            b' ' | b'\t' | b'\n' | b'\r' => JsonFsmState::InObjectKeyOrEnd,
            b'}' => {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    JsonFsmState::Accept
                } else {
                    JsonFsmState::AfterValue
                }
            }
            b'"' => JsonFsmState::InString,
            _ => JsonFsmState::Reject,
        },
        JsonFsmState::InString => match b {
            b'\\' => JsonFsmState::InStringEscape,
            b'"' => JsonFsmState::ExpectColon,
            0x00..=0x1F => JsonFsmState::Reject,
            _ => JsonFsmState::InString,
        },
        JsonFsmState::InStringEscape => JsonFsmState::InString,
        JsonFsmState::ExpectColon => match b {
            b' ' | b'\t' | b'\n' | b'\r' => JsonFsmState::ExpectColon,
            b':' => JsonFsmState::ExpectValue,
            _ => JsonFsmState::Reject,
        },
        JsonFsmState::ExpectValue => match b {
            b' ' | b'\t' | b'\n' | b'\r' => JsonFsmState::ExpectValue,
            b'{' if *depth < 32 => {
                *depth += 1;
                JsonFsmState::InObjectKeyOrEnd
            }
            b'0'..=b'9' => JsonFsmState::AfterValue,
            _ => JsonFsmState::Reject,
        },
        JsonFsmState::AfterValue => match b {
            b' ' | b'\t' | b'\n' | b'\r' => JsonFsmState::AfterValue,
            b',' => JsonFsmState::InObjectKeyOrEnd,
            b'}' => {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    JsonFsmState::Accept
                } else {
                    JsonFsmState::AfterValue
                }
            }
            _ => JsonFsmState::Reject,
        },
    }
}

fn fuzz_grammar_fsm(rng: &mut SplitMix64) {
    // 1. StopSequenceMatcher FSM
    let n_seqs = rng.next_usize(5);
    let mut seqs = Vec::with_capacity(n_seqs);
    for _ in 0..n_seqs {
        let slen = rng.next_usize(5);
        let mut seq = Vec::with_capacity(slen);
        for _ in 0..slen {
            seq.push(rng.next_u32() % 16);
        }
        seqs.push(seq);
    }
    let mut matcher = StopSequenceMatcher::new(seqs);
    let stream_len = rng.next_usize(32);
    for _ in 0..stream_len {
        let tok = if rng.next_usize(8) == 0 {
            u32::MAX
        } else {
            rng.next_u32() % 16
        };
        let _ = matcher.push(tok);
    }
    matcher.reset();

    // 2. ChatTemplateFormatter (including format_for_model across families + random strings) + Modelfile parser
    const CHAT_MODEL_HINTS: &[&str] = &[
        "qwen3_5",
        "bonsai",
        "inkling2_loop",
        "llama4",
        "gemma4",
        "deepseek_v32",
        "glm_moe_dsa",
        "kimi_k2",
        "gpt_oss",
        "mistral3",
        "lfm2",
        "smollm3",
    ];
    let n_msgs = rng.next_usize(4);
    let mut msgs = Vec::with_capacity(n_msgs);
    for _ in 0..n_msgs {
        let role = match rng.next_usize(5) {
            0 => "system".to_string(),
            1 => "user".to_string(),
            2 => "assistant".to_string(),
            3 => "model".to_string(),
            _ => rng.next_utf8(16),
        };
        msgs.push(ChatMessage {
            role,
            content: rng.next_utf8(48),
        });
    }
    let sys = rng.next_utf8(24);
    let sys_opt = if rng.next_usize(4) == 0 {
        None
    } else {
        Some(sys.as_str())
    };
    let _ = ChatTemplateFormatter::format(&msgs, sys_opt);
    let model_hint = if rng.next_usize(2) == 0 {
        CHAT_MODEL_HINTS[rng.next_usize(CHAT_MODEL_HINTS.len())].to_string()
    } else {
        rng.next_utf8(24)
    };
    let _ = ChatTemplateFormatter::format_for_model(&model_hint, &msgs, sys_opt);

    let mf_text = format!(
        "# fuzz\nFROM {}\nSYSTEM {}\nPARAMETER temp {}\n{}\n",
        rng.next_utf8(16),
        rng.next_utf8(24),
        rng.next_u32(),
        rng.next_utf8(32)
    );
    let _ = Modelfile::parse_str(&mf_text);

    // 3. Constrained JSON-grammar FSM transition check
    let raw = rng.next_bytes(64);
    let mut state = JsonFsmState::Start;
    let mut depth = 0usize;
    for &b in &raw {
        state = step_json_fsm(state, &mut depth, b);
    }
    let _ = serde_json::from_slice::<serde_json::Value>(&raw);
}

struct FuzzTokenizers {
    bpe_word: BpeTokenizer,
    bpe_byte: BpeTokenizer,
    sp: SentencePieceTokenizer,
    tik: TiktokenTokenizer,
}

impl FuzzTokenizers {
    fn new() -> Self {
        let mut word_vocab = HashMap::new();
        for (idx, tok) in ["a", "b", "ab", "hello", "world", "<0x00>", "<0x0A>"]
            .iter()
            .enumerate()
        {
            word_vocab.insert((*tok).to_string(), idx as TokenId);
        }
        let mut word_merges = HashMap::new();
        word_merges.insert(("a".to_string(), "b".to_string()), 0);
        let bpe_word = BpeTokenizer::new(word_vocab, word_merges, Some(100), Some(101));

        let mut byte_vocab = HashMap::new();
        byte_vocab.insert("\u{0120}".to_string(), 0);
        byte_vocab.insert("\u{0120}a".to_string(), 1);
        byte_vocab.insert("a".to_string(), 2);
        byte_vocab.insert("b".to_string(), 3);
        let mut byte_merges = HashMap::new();
        byte_merges.insert(("\u{0120}".to_string(), "a".to_string()), 0);
        let bpe_byte = BpeTokenizer::new(byte_vocab, byte_merges, Some(100), Some(101));

        let mut sp_vocab = HashMap::new();
        let mut sp_scores = HashMap::new();
        for (idx, piece) in [
            "<unk>",
            "\u{2581}",
            "\u{2581}a",
            "a",
            "b",
            "<0x20>",
            "<0x00>",
        ]
        .iter()
        .enumerate()
        {
            let id = idx as TokenId;
            sp_vocab.insert((*piece).to_string(), id);
            sp_scores.insert(id, -(idx as f32));
        }
        let sp = SentencePieceTokenizer::new(sp_vocab, sp_scores, Some(100), Some(101));

        let mut tik_enc = HashMap::new();
        tik_enc.insert(b"a".to_vec(), 0);
        tik_enc.insert(b"b".to_vec(), 1);
        tik_enc.insert(b"ab".to_vec(), 2);
        tik_enc.insert(b" ".to_vec(), 3);
        let mut tik_special = HashMap::new();
        tik_special.insert("<|endoftext|>".to_string(), 50256);
        tik_special.insert("<|im_start|>".to_string(), 50257);
        let tik = TiktokenTokenizer::new(tik_enc, tik_special, Some(50256), Some(50257));

        Self {
            bpe_word,
            bpe_byte,
            sp,
            tik,
        }
    }
}

fn fuzz_tokenizer_input(rng: &mut SplitMix64, toks: &FuzzTokenizers) {
    let mut text = rng.next_utf8(64);
    if rng.next_usize(4) == 0 {
        text.push_str("<|im_start|>hello world<|endoftext|>");
    }
    let add_special = rng.next_usize(2) == 0;

    let mut rand_ids = Vec::with_capacity(16);
    for _ in 0..rng.next_usize(16) {
        let id = match rng.next_usize(4) {
            0 => u32::MAX,
            1 => 100,
            2 => 50256,
            _ => rng.next_u32() % 16,
        };
        rand_ids.push(id);
    }

    for tok in [
        &toks.bpe_word as &dyn Tokenizer,
        &toks.bpe_byte as &dyn Tokenizer,
        &toks.sp as &dyn Tokenizer,
        &toks.tik as &dyn Tokenizer,
    ] {
        if let Ok(ids) = tok.encode(&text, add_special) {
            let _ = tok.decode(&ids);
        }
        let _ = tok.decode(&rand_ids);
    }
}

fn ensure_scratch_parent(path: &Path) {
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
}

#[test]
fn g5_fuzz_safety_10000() {
    let mut rng = SplitMix64::new(0xA1B2_C3D4_E5F6_0708);
    let scratch = TempScratch::new();
    ensure_scratch_parent(&scratch.gguf_path);
    let tokenizers = FuzzTokenizers::new();

    let mut counts = [0usize; 6];
    let labels = [
        "gguf_header",
        "tensor_shape",
        "quant_block",
        "arch_spec",
        "grammar_fsm",
        "tokenizer_input",
    ];

    for iter in 0..TOTAL_ITERATIONS {
        let gen_idx = iter % 6;
        counts[gen_idx] += 1;
        let case_start = Instant::now();

        let res = catch_unwind(AssertUnwindSafe(|| match gen_idx {
            0 => fuzz_gguf_header(&mut rng, &scratch),
            1 => fuzz_tensor_shape(&mut rng, &scratch),
            2 => fuzz_quant_block(&mut rng, &scratch),
            3 => fuzz_arch_spec(&mut rng, &scratch),
            4 => fuzz_grammar_fsm(&mut rng),
            _ => fuzz_tokenizer_input(&mut rng, &tokenizers),
        }));

        let elapsed = case_start.elapsed();
        assert!(
            res.is_ok(),
            "G5 panic in generator '{}' at iter={iter}",
            labels[gen_idx]
        );
        assert!(
            elapsed < PER_CASE_TIMEOUT,
            "G5 timeout in generator '{}' at iter={iter}: {:?}",
            labels[gen_idx],
            elapsed
        );
    }

    assert_eq!(counts.iter().sum::<usize>(), TOTAL_ITERATIONS);
    assert!(counts.iter().all(|&c| c >= 1666));
    println!(
        "G5 generators verified: gguf_header={} tensor_shape={} quant_block={} arch_spec={} grammar_fsm={} tokenizer_input={}",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]
    );
    println!("FUZZ_10000_OK");
}
