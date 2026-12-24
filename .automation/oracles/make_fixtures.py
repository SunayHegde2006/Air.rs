#!/usr/bin/env python3
"""Generate and verify G2 golden fixtures + SHA256 manifests for Air.rs v2.0.0.

Supports all 7 frozen architectures from 16.md §5.3:
  llama, gemma2, gemma3, qwen3_next, deepseek_v2, mamba2, bert
and 7 latest architectures (--include-latest):
  bonsai25, inkling2, gemma4, llama4, gpt_oss, glm5, lfm2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

SEED = 0xC0FFEE
ROOT_DIR = Path(__file__).resolve().parents[2]
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
SEQ_LEN = 32

ARCHS: dict[str, dict[str, Any]] = {
    "llama": {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
    },
    "gemma2": {
        "model_type": "gemma2",
        "architectures": ["Gemma2ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "sliding_window": 64,
        "query_pre_attn_scalar": 16,
        "attention_bias": False,
        "tie_word_embeddings": True,
    },
    "gemma3": {
        "model_type": "gemma3_text",
        "architectures": ["Gemma3ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "sliding_window": 32,
        "sliding_window_pattern": 6,
        "query_pre_attn_scalar": 16,
        "attention_bias": False,
        "tie_word_embeddings": True,
    },
    "qwen3_next": {
        "model_type": "qwen3_next",
        "architectures": ["Qwen3NextForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "full_attention_interval": 4,
        "partial_rotary_factor": 0.5,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    },
    "deepseek_v2": {
        "model_type": "deepseek_v2",
        "architectures": ["DeepseekV2ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
    },
    "mamba2": {
        "model_type": "mamba2",
        "architectures": ["Mamba2ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_heads": 4,
        "head_dim": 32,
        "expand": 2,
        "state_size": 16,
        "conv_kernel": 4,
        "n_groups": 1,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "use_bias": False,
        "use_conv_bias": True,
        "tie_word_embeddings": False,
    },
    "bert": {
        "model_type": "bert",
        "architectures": ["BertForMaskedLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 128,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
        "is_decoder": False,
        "tie_word_embeddings": True,
    },
}

LATEST_ARCHS: dict[str, dict[str, Any]] = {
    "bonsai25": {
        "model_type": "qwen3_8",
        "architectures": ["Qwen3_8ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "tie_word_embeddings": False,
        "num_nextn_predict_layers": 1,
        "hadamard": {
            "block_size": 64,
            "apply_to_activations": True,
        },
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "full_attention_interval": 2,
            "partial_rotary_factor": 0.5,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "hidden_act": "silu",
        },
    },
    "inkling2": {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": 16,
        "local_layer_ids": [0, 1, 2],
        "sconv_kernel_size": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "loop_config": {
            "core_start": 1,
            "core_end": 3,
            "num_passes": 2,
            "gate_rank": 8,
        },
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
    },
    "gemma4": {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "global_head_dim": 16,
        "hidden_size_per_layer_input": 16,
        "num_kv_shared_layers": 1,
        "attention_k_eq_v": True,
        "sliding_window": 16,
        "sliding_window_pattern": 2,
        "partial_rotary_factor": 0.5,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "tie_word_embeddings": True,
    },
    "llama4": {
        "model_type": "llama4",
        "architectures": ["Llama4ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "attention_chunk_size": 8,
        "no_rope_layers": [0, 1],
        "attn_temperature_tuning": True,
        "attn_scale": 0.1,
        "floor_scale": 4.0,
        "use_qk_norm": True,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": False,
    },
    "gpt_oss": {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 8,
        "swiglu_limit": 2.0,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 150000.0,
        "tie_word_embeddings": False,
    },
    "glm5": {
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["sparse", "full_attention"],
        "kv_lora_rank": 32,
        "indexer_dim": 16,
        "index_head_dim": 16,
        "index_topk": 8,
        "first_k_dense_replace": 1,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    },
    "lfm2": {
        "model_type": "lfm2",
        "architectures": ["Lfm2ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["conv", "full_attention"],
        "conv_L_cache": 2,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
    },
}


def _flat_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        return {**cfg, **tc}
    return cfg


def build_arch_spec(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Build ArchSpec JSON matching 16.md §3.1."""
    if name == "llama":
        return {
            "mixer": "Sdpa",
            "kv_sharing": {"Grouped": cfg["num_attention_heads"] // cfg["num_key_value_heads"]},
            "position": {"Rope": {"theta": cfg["rope_theta"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": "SwiGlu",
            "gate": "None",
            "logit_xform": "None",
            "flags": [],
            "layer_pattern": "Uniform",
        }
    if name == "gemma2":
        return {
            "mixer": {"SlidingWindow": {"window": cfg["sliding_window"]}},
            "kv_sharing": {"Grouped": cfg["num_attention_heads"] // cfg["num_key_value_heads"]},
            "position": {"Rope": {"theta": cfg["rope_theta"]}},
            "norm": "RmsNormZeroCentered",
            "norm_place": "Sandwich",
            "ffn": "GeGlu",
            "gate": "None",
            "logit_xform": {
                "Softcap": {
                    "attn": cfg["attn_logit_softcapping"],
                    "final_": cfg["final_logit_softcapping"],
                }
            },
            "flags": ["TIED_EMBEDDINGS"],
            "layer_pattern": {"Periodic": {"period": 2, "global_at": 1}},
        }
    if name == "gemma3":
        return {
            "mixer": {"SlidingWindow": {"window": cfg["sliding_window"]}},
            "kv_sharing": {"Grouped": cfg["num_attention_heads"] // cfg["num_key_value_heads"]},
            "position": {"Rope": {"theta": cfg["rope_theta"]}},
            "norm": "RmsNormZeroCentered",
            "norm_place": "Sandwich",
            "ffn": "GeGlu",
            "gate": "None",
            "logit_xform": "None",
            "flags": ["TIED_EMBEDDINGS", "QK_NORM"],
            "layer_pattern": {"Periodic": {"period": 6, "global_at": 5}},
        }
    if name == "qwen3_next":
        rope_dim = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
        return {
            "mixer": {"GatedDeltaNet": {"d_state": cfg["linear_key_head_dim"], "channel_gate": False}},
            "kv_sharing": {"Grouped": cfg["num_attention_heads"] // cfg["num_key_value_heads"]},
            "position": {"RopePartial": {"theta": cfg["rope_theta"], "dim": rope_dim}},
            "norm": "RmsNormZeroCentered",
            "norm_place": "Pre",
            "ffn": "SwiGlu",
            "gate": "OutputGate",
            "logit_xform": "None",
            "flags": ["QK_NORM"],
            "layer_pattern": {"Periodic": {"period": 4, "global_at": 3}},
        }
    if name == "deepseek_v2":
        return {
            "mixer": {"Mla": {"d_latent": cfg["kv_lora_rank"], "d_rope": cfg["qk_rope_head_dim"]}},
            "kv_sharing": {"Latent": cfg["kv_lora_rank"]},
            "position": {"RopePartial": {"theta": cfg["rope_theta"], "dim": cfg["qk_rope_head_dim"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": "SwiGlu",
            "gate": "None",
            "logit_xform": "None",
            "flags": [],
            "layer_pattern": "Uniform",
        }
    if name == "mamba2":
        return {
            "mixer": {
                "Mamba2": {
                    "d_state": cfg["state_size"],
                    "d_conv": cfg["conv_kernel"],
                    "n_groups": cfg["n_groups"],
                }
            },
            "kv_sharing": "Full",
            "position": "None",
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": "SwiGlu",
            "gate": "None",
            "logit_xform": "None",
            "flags": [],
            "layer_pattern": "Uniform",
        }
    if name == "bert":
        return {
            "mixer": "Sdpa",
            "kv_sharing": "Full",
            "position": "None",
            "norm": "LayerNorm",
            "norm_place": "Post",
            "ffn": "Gelu",
            "gate": "None",
            "logit_xform": "None",
            "flags": ["TIED_EMBEDDINGS", "BIDIRECTIONAL"],
            "layer_pattern": "Uniform",
        }
    fc = _flat_cfg(cfg)
    if name == "bonsai25":
        rope_dim = int(round(fc["head_dim"] * fc["partial_rotary_factor"]))
        interval = fc["full_attention_interval"]
        return {
            "mixer": {"GatedDeltaNet": {"d_state": fc["linear_key_head_dim"], "channel_gate": False}},
            "kv_sharing": {"Grouped": fc["num_attention_heads"] // fc["num_key_value_heads"]},
            "position": {"RopePartial": {"theta": fc["rope_theta"], "dim": rope_dim}},
            "norm": "RmsNormZeroCentered",
            "norm_place": "Pre",
            "ffn": "SwiGlu",
            "gate": "OutputGate",
            "logit_xform": "None",
            "flags": ["QK_NORM", "MTP_HEADS"],
            "layer_pattern": {"Periodic": {"period": interval, "global_at": interval - 1}},
        }
    if name == "inkling2":
        sw = fc["sliding_window"]
        local_set = set(fc["local_layer_ids"])
        mixers = [
            {"SlidingWindow": {"window": sw}} if l in local_set else "Sdpa"
            for l in range(fc["num_hidden_layers"])
        ]
        return {
            "mixer": {"SlidingWindow": {"window": sw}},
            "kv_sharing": {"Grouped": fc["num_attention_heads"] // fc["num_key_value_heads"]},
            "position": {"Rope": {"theta": fc["rope_theta"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": {
                "MoeTopK": {
                    "n_experts": fc["num_local_experts"],
                    "k": fc["num_experts_per_tok"],
                    "router": "Softmax",
                }
            },
            "gate": "None",
            "logit_xform": "None",
            "flags": ["QK_NORM"],
            "layer_pattern": {"Explicit": mixers},
        }
    if name == "gemma4":
        rope_dim = int(round(fc["head_dim"] * fc["partial_rotary_factor"]))
        period = fc["sliding_window_pattern"]
        return {
            "mixer": {"SlidingWindow": {"window": fc["sliding_window"]}},
            "kv_sharing": {"Grouped": fc["num_attention_heads"] // fc["num_key_value_heads"]},
            "position": {"RopePartial": {"theta": fc["rope_theta"], "dim": rope_dim}},
            "norm": "RmsNorm",
            "norm_place": "Sandwich",
            "ffn": "GeGlu",
            "gate": "None",
            "logit_xform": "None",
            "flags": ["TIED_EMBEDDINGS", "QK_NORM"],
            "layer_pattern": {"Periodic": {"period": period, "global_at": period - 1}},
        }
    if name == "llama4":
        return {
            "mixer": "Sdpa",
            "kv_sharing": {"Grouped": fc["num_attention_heads"] // fc["num_key_value_heads"]},
            "position": {"Rope": {"theta": fc["rope_theta"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": {
                "MoeShared": {
                    "n_routed": fc["num_local_experts"],
                    "n_shared": fc["n_shared_experts"],
                    "k": fc["num_experts_per_tok"],
                    "router": "Softmax",
                }
            },
            "gate": "None",
            "logit_xform": "None",
            "flags": ["QK_NORM"],
            "layer_pattern": "Uniform",
        }
    if name == "gpt_oss":
        sw = fc["sliding_window"]
        return {
            "mixer": {"SlidingWindow": {"window": sw}},
            "kv_sharing": {"Grouped": fc["num_attention_heads"] // fc["num_key_value_heads"]},
            "position": {"Rope": {"theta": fc["rope_theta"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": {
                "MoeTopK": {
                    "n_experts": fc["num_local_experts"],
                    "k": fc["num_experts_per_tok"],
                    "router": "Softmax",
                }
            },
            "gate": "None",
            "logit_xform": "None",
            "flags": [],
            "layer_pattern": {"Explicit": [{"SlidingWindow": {"window": sw}}, "Sdpa"]},
        }
    if name == "glm5":
        idx_dim = fc["index_head_dim"]
        topk = fc["index_topk"]
        return {
            "mixer": {"LearnedSparse": {"indexer_dim": idx_dim, "top_k": topk}},
            "kv_sharing": {"Latent": fc["kv_lora_rank"]},
            "position": {"Rope": {"theta": fc["rope_theta"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": {
                "MoeShared": {
                    "n_routed": fc["num_local_experts"],
                    "n_shared": fc["n_shared_experts"],
                    "k": fc["num_experts_per_tok"],
                    "router": "SigmoidBias",
                }
            },
            "gate": "None",
            "logit_xform": "None",
            "flags": [],
            "layer_pattern": {
                "Explicit": [{"LearnedSparse": {"indexer_dim": idx_dim, "top_k": topk}}, "Sdpa"]
            },
        }
    if name == "lfm2":
        k_sz = fc["conv_L_cache"]
        return {
            "mixer": {"ShortConv": {"kernel": k_sz}},
            "kv_sharing": {"Grouped": fc["num_attention_heads"] // fc["num_key_value_heads"]},
            "position": {"Rope": {"theta": fc["rope_theta"]}},
            "norm": "RmsNorm",
            "norm_place": "Pre",
            "ffn": "SwiGlu",
            "gate": "None",
            "logit_xform": "None",
            "flags": ["QK_NORM"],
            "layer_pattern": {"Explicit": [{"ShortConv": {"kernel": k_sz}}, "Sdpa"]},
        }
    raise ValueError(f"Unknown architecture: {name}")


# ---------------------------------------------------------------------------
# Safetensors binary writer & reader (FP32)
# ---------------------------------------------------------------------------


def save_safetensors(tensors: dict[str, np.ndarray], path: Path) -> None:
    """Serialize FP32 tensors into a valid HuggingFace .safetensors file."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    chunks: list[bytes] = []
    for key in sorted(tensors):
        arr = np.ascontiguousarray(tensors[key], dtype="<f4")
        raw = arr.tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad

    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Parse and validate a HuggingFace .safetensors file into FP32 arrays."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: truncated safetensors header")
    (header_len,) = struct.unpack("<Q", raw[:8])
    data_start = 8 + header_len
    if data_start > len(raw):
        raise ValueError(f"{path}: header_len {header_len} exceeds file size {len(raw)}")
    header = json.loads(raw[8:data_start].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header must be a JSON object")

    payload = raw[data_start:]
    tensors: dict[str, np.ndarray] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype = meta["dtype"]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        if dtype != "F32":
            raise ValueError(f"{path}:{key}: expected F32, got {dtype}")
        if start < 0 or end < start or end > len(payload):
            raise ValueError(f"{path}:{key}: invalid offsets {[start, end]}")
        expected_bytes = int(math.prod(shape)) * 4
        if end - start != expected_bytes:
            raise ValueError(f"{path}:{key}: byte size mismatch {end - start} != {expected_bytes}")
        arr = np.frombuffer(payload[start:end], dtype="<f4").reshape(shape).copy()
        tensors[key] = arr.astype(np.float32, copy=False)
    return tensors


# ---------------------------------------------------------------------------
# Primitive FP32 math ops (matching ArchSpec / 16.md §3.1, §4.6-4.9)
# ---------------------------------------------------------------------------


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float, zero_centered: bool = False) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    inv_rms = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    scale = (np.float32(1.0) + w) if zero_centered else w
    return (x32 * inv_rms * scale).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    return ((x32 - mean) / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x * sigmoid(x)).astype(np.float32)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0)))).astype(np.float32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = np.float32(math.sqrt(2.0 / math.pi))
    return (0.5 * x * (1.0 + np.tanh(c * (x + np.float32(0.044715) * (x ** 3))))).astype(np.float32)


def gelu_exact(x: np.ndarray) -> np.ndarray:
    v_erf = np.vectorize(math.erf, otypes=[np.float32])
    return (0.5 * x * (1.0 + v_erf(x / np.float32(math.sqrt(2.0))))).astype(np.float32)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    denom = np.sqrt(np.maximum(np.sum(x * x, axis=axis, keepdims=True), np.float32(eps)))
    return (x / denom).astype(np.float32)


def apply_rope(x: np.ndarray, theta: float, rope_dim: int | None = None) -> np.ndarray:
    """Half-split RoPE matching crates/air-core/src/arch/rope.rs and HF rotate_half.

    x shape: [seq_len, n_heads, head_dim]
    """
    seq_len, _, head_dim = x.shape
    rot = head_dim if rope_dim is None else rope_dim
    half = rot // 2
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    freqs = 1.0 / (np.float32(theta) ** (2.0 * np.arange(half, dtype=np.float32) / np.float32(rot)))
    angles = pos * freqs[None, :]  # [T, half]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    x_rot = x[:, :, :rot]
    x0 = x_rot[:, :, :half]
    x1 = x_rot[:, :, half:]
    out_rot = np.concatenate([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1)
    if rot == head_dim:
        return out_rot.astype(np.float32)
    return np.concatenate([out_rot, x[:, :, rot:]], axis=-1).astype(np.float32)


def hadamard_transform(x: np.ndarray, block_size: int) -> np.ndarray:
    """In-place-equivalent orthonormal Walsh-Hadamard transform over blocks of rows in x [T, in_dim]."""
    in_dim = x.shape[-1]
    if in_dim <= 1 or block_size <= 1:
        return x.astype(np.float32, copy=False)
    lim = min(block_size, in_dim)
    eff_bs = 1 << (lim.bit_length() - 1)
    if eff_bs <= 1:
        return x.astype(np.float32, copy=False)
    n_blocks = in_dim // eff_bs
    used = n_blocks * eff_bs
    buf = x.astype(np.float32, copy=True)
    blk = buf[:, :used].reshape(-1, n_blocks, eff_bs)
    h = 1
    while h < eff_bs:
        blk_v = blk.reshape(-1, n_blocks, eff_bs // (2 * h), 2, h)
        a = blk_v[..., 0, :].copy()
        b = blk_v[..., 1, :].copy()
        blk_v[..., 0, :] = a + b
        blk_v[..., 1, :] = a - b
        h <<= 1
    blk *= np.float32(1.0 / math.sqrt(eff_bs))
    buf[:, :used] = blk.reshape(-1, used)
    return buf.astype(np.float32)


def causal_conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """Exact causal depthwise 1D convolution matching forward.rs::causal_conv1d."""
    seq_len, channels = x.shape
    w2 = weight.reshape(channels, -1)
    kernel = w2.shape[1]
    padded = np.pad(x.astype(np.float32, copy=False), ((kernel - 1, 0), (0, 0)), mode="constant")
    out = np.zeros((seq_len, channels), dtype=np.float32)
    for k in range(kernel):
        out += padded[k : k + seq_len] * w2[None, :, k]
    if bias is not None:
        out += bias[None, :]
    return out.astype(np.float32)


def sdpa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float,
    causal: bool = True,
    window: int | None = None,
    attn_softcap: float | None = None,
    chunk_size: int | None = None,
    sinks: np.ndarray | None = None,
) -> np.ndarray:
    """Scaled dot-product attention with optional GQA, SWA, chunking, sinks, and softcap.

    q: [T, n_q, d_qk], k: [T, n_kv, d_qk], v: [T, n_kv, d_v]
    """
    seq_len, n_q, _ = q.shape
    _, n_kv, _ = k.shape
    if n_q != n_kv:
        rep = n_q // n_kv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)

    # [n_q, T, d] @ [n_q, d, T] -> [n_q, T, T]
    qt = np.transpose(q, (1, 0, 2))
    kt = np.transpose(k, (1, 2, 0))
    vt = np.transpose(v, (1, 0, 2))

    scores = (qt @ kt) * np.float32(scale)
    if attn_softcap is not None:
        c = np.float32(attn_softcap)
        scores = c * np.tanh(scores / c)

    if causal or window is not None or (chunk_size is not None and window is None):
        i = np.arange(seq_len)[:, None]
        j = np.arange(seq_len)[None, :]
        mask = np.zeros((seq_len, seq_len), dtype=bool)
        if causal:
            mask |= j > i
        if window is not None:
            mask |= (i - j) >= window
        elif chunk_size is not None and chunk_size > 0:
            mask |= (i // chunk_size) != (j // chunk_size)
        scores = np.where(mask[None, :, :], np.float32(-1e9), scores)

    if sinks is not None:
        s_col = sinks.astype(np.float32, copy=False)[:, None, None]
        m = np.maximum(np.max(scores, axis=-1, keepdims=True), s_col)
        e = np.exp(scores - m)
        e_sink = np.exp(s_col - m)
        denom = np.maximum(np.sum(e, axis=-1, keepdims=True) + e_sink, np.float32(1e-30))
        probs = (e / denom).astype(np.float32)
    else:
        probs = softmax(scores, axis=-1)
    out = probs @ vt  # [n_q, T, d_v]
    return np.transpose(out, (1, 0, 2)).astype(np.float32)


# ---------------------------------------------------------------------------
# Deterministic weight synthesis & pure FP32 reference forward passes
# ---------------------------------------------------------------------------


def _randn(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    return (rng.standard_normal(shape) * std).astype(np.float32)


def _proj(rng: np.random.Generator, out_f: int, in_f: int) -> np.ndarray:
    return _randn(rng, (out_f, in_f), 1.0 / math.sqrt(in_f))


def _norm_w(rng: np.random.Generator, dim: int, zero_centered: bool = False) -> np.ndarray:
    base = 0.0 if zero_centered else 1.0
    return (base + rng.standard_normal(dim) * 0.05).astype(np.float32)


def build_weights_pure(name: str, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Deterministically generate FP32 safetensors weights from SEED=0xC0FFEE."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    v = cfg["vocab_size"]
    d = cfg["hidden_size"]
    w: dict[str, np.ndarray] = {}

    if name == "llama":
        inter = cfg["intermediate_size"]
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
            w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name in ("gemma2", "gemma3"):
        inter = cfg["intermediate_size"]
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.15)
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
            w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
            if name == "gemma3":
                w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, hd, zero_centered=True)
                w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, hd, zero_centered=True)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.pre_feedforward_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
            w[f"{p}.post_feedforward_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
        w["model.norm.weight"] = _norm_w(rng, d, zero_centered=True)
        return w

    if name == "qwen3_next":
        inter = cfg["intermediate_size"]
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        l_nkh, l_nvh = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        l_kd, l_vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        interval = cfg["full_attention_interval"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            if (i + 1) % interval == 0:
                w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
                w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
                w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
                w[f"{p}.self_attn.g_proj.weight"] = _proj(rng, nh * hd, d)
                w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
                w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, hd, zero_centered=True)
                w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, hd, zero_centered=True)
            else:
                w[f"{p}.linear_attn.q_proj.weight"] = _proj(rng, l_nkh * l_kd, d)
                w[f"{p}.linear_attn.k_proj.weight"] = _proj(rng, l_nkh * l_kd, d)
                w[f"{p}.linear_attn.v_proj.weight"] = _proj(rng, l_nvh * l_vd, d)
                w[f"{p}.linear_attn.a_proj.weight"] = _proj(rng, l_nvh, d)
                w[f"{p}.linear_attn.b_proj.weight"] = _proj(rng, l_nvh, d)
                w[f"{p}.linear_attn.g_proj.weight"] = _proj(rng, l_nvh * l_vd, d)
                w[f"{p}.linear_attn.A_log"] = rng.uniform(-1.5, -0.2, size=(l_nvh,)).astype(np.float32)
                w[f"{p}.linear_attn.dt_bias"] = _randn(rng, (l_nvh,), 0.1)
                w[f"{p}.linear_attn.norm.weight"] = _norm_w(rng, l_vd, zero_centered=True)
                w[f"{p}.linear_attn.out_proj.weight"] = _proj(rng, d, l_nvh * l_vd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
        w["model.norm.weight"] = _norm_w(rng, d, zero_centered=True)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "deepseek_v2":
        inter = cfg["intermediate_size"]
        nh = cfg["num_attention_heads"]
        qlr, kvlr = cfg["q_lora_rank"], cfg["kv_lora_rank"]
        qn, qr, vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.self_attn.q_a_proj.weight"] = _proj(rng, qlr, d)
            w[f"{p}.self_attn.q_a_layernorm.weight"] = _norm_w(rng, qlr)
            w[f"{p}.self_attn.q_b_proj.weight"] = _proj(rng, nh * (qn + qr), qlr)
            w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = _proj(rng, kvlr + qr, d)
            w[f"{p}.self_attn.kv_a_layernorm.weight"] = _norm_w(rng, kvlr)
            w[f"{p}.self_attn.kv_b_proj.weight"] = _proj(rng, nh * (qn + vd), kvlr)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * vd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "mamba2":
        d_inner = cfg["expand"] * d
        nh = cfg["num_heads"]
        ds, dc, ng = cfg["state_size"], cfg["conv_kernel"], cfg["n_groups"]
        d_conv_in = d_inner + 2 * ng * ds
        d_in_proj = d_inner + d_conv_in + nh
        w["backbone.embeddings.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(cfg["num_hidden_layers"]):
            p = f"backbone.layers.{i}"
            w[f"{p}.norm.weight"] = _norm_w(rng, d)
            w[f"{p}.mixer.in_proj.weight"] = _proj(rng, d_in_proj, d)
            w[f"{p}.mixer.conv1d.weight"] = _randn(rng, (d_conv_in, 1, dc), 1.0 / math.sqrt(dc))
            w[f"{p}.mixer.conv1d.bias"] = _randn(rng, (d_conv_in,), 0.05)
            w[f"{p}.mixer.dt_bias"] = _randn(rng, (nh,), 0.1)
            w[f"{p}.mixer.A_log"] = rng.uniform(-1.5, -0.2, size=(nh,)).astype(np.float32)
            w[f"{p}.mixer.D"] = (1.0 + _randn(rng, (nh,), 0.1)).astype(np.float32)
            w[f"{p}.mixer.norm.weight"] = _norm_w(rng, d_inner)
            w[f"{p}.mixer.out_proj.weight"] = _proj(rng, d, d_inner)
        w["backbone.norm_f.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "bert":
        inter = cfg["intermediate_size"]
        max_pos = cfg["max_position_embeddings"]
        tv = cfg["type_vocab_size"]
        w["bert.embeddings.word_embeddings.weight"] = _randn(rng, (v, d), 0.2)
        w["bert.embeddings.position_embeddings.weight"] = _randn(rng, (max_pos, d), 0.05)
        w["bert.embeddings.token_type_embeddings.weight"] = _randn(rng, (tv, d), 0.05)
        w["bert.embeddings.LayerNorm.weight"] = _norm_w(rng, d)
        w["bert.embeddings.LayerNorm.bias"] = _randn(rng, (d,), 0.02)
        for i in range(cfg["num_hidden_layers"]):
            p = f"bert.encoder.layer.{i}"
            for proj in ("query", "key", "value"):
                w[f"{p}.attention.self.{proj}.weight"] = _proj(rng, d, d)
                w[f"{p}.attention.self.{proj}.bias"] = _randn(rng, (d,), 0.02)
            w[f"{p}.attention.output.dense.weight"] = _proj(rng, d, d)
            w[f"{p}.attention.output.dense.bias"] = _randn(rng, (d,), 0.02)
            w[f"{p}.attention.output.LayerNorm.weight"] = _norm_w(rng, d)
            w[f"{p}.attention.output.LayerNorm.bias"] = _randn(rng, (d,), 0.02)
            w[f"{p}.intermediate.dense.weight"] = _proj(rng, inter, d)
            w[f"{p}.intermediate.dense.bias"] = _randn(rng, (inter,), 0.02)
            w[f"{p}.output.dense.weight"] = _proj(rng, d, inter)
            w[f"{p}.output.dense.bias"] = _randn(rng, (d,), 0.02)
            w[f"{p}.output.LayerNorm.weight"] = _norm_w(rng, d)
            w[f"{p}.output.LayerNorm.bias"] = _randn(rng, (d,), 0.02)
        w["cls.predictions.transform.dense.weight"] = _proj(rng, d, d)
        w["cls.predictions.transform.dense.bias"] = _randn(rng, (d,), 0.02)
        w["cls.predictions.transform.LayerNorm.weight"] = _norm_w(rng, d)
        w["cls.predictions.transform.LayerNorm.bias"] = _randn(rng, (d,), 0.02)
        w["cls.predictions.bias"] = _randn(rng, (v,), 0.02)
        return w

    fc = _flat_cfg(cfg)

    if name == "bonsai25":
        inter = fc["intermediate_size"]
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        l_nkh, l_nvh = fc["linear_num_key_heads"], fc["linear_num_value_heads"]
        l_kd, l_vd = fc["linear_key_head_dim"], fc["linear_value_head_dim"]
        interval = fc["full_attention_interval"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(fc["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            if (i + 1) % interval == 0:
                w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
                w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
                w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
                w[f"{p}.self_attn.g_proj.weight"] = _proj(rng, nh * hd, d)
                w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
                w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, hd, zero_centered=True)
                w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, hd, zero_centered=True)
            else:
                w[f"{p}.linear_attn.q_proj.weight"] = _proj(rng, l_nkh * l_kd, d)
                w[f"{p}.linear_attn.k_proj.weight"] = _proj(rng, l_nkh * l_kd, d)
                w[f"{p}.linear_attn.v_proj.weight"] = _proj(rng, l_nvh * l_vd, d)
                w[f"{p}.linear_attn.a_proj.weight"] = _proj(rng, l_nvh, d)
                w[f"{p}.linear_attn.b_proj.weight"] = _proj(rng, l_nvh, d)
                w[f"{p}.linear_attn.g_proj.weight"] = _proj(rng, l_nvh * l_vd, d)
                w[f"{p}.linear_attn.A_log"] = rng.uniform(-1.5, -0.2, size=(l_nvh,)).astype(np.float32)
                w[f"{p}.linear_attn.dt_bias"] = _randn(rng, (l_nvh,), 0.1)
                w[f"{p}.linear_attn.norm.weight"] = _norm_w(rng, l_vd, zero_centered=True)
                w[f"{p}.linear_attn.out_proj.weight"] = _proj(rng, d, l_nvh * l_vd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
        w["model.norm.weight"] = _norm_w(rng, d, zero_centered=True)
        w["lm_head.weight"] = _proj(rng, v, d)
        for k in range(fc.get("num_nextn_predict_layers", 0)):
            pm = f"mtp.layers.{k}"
            w[f"{pm}.enorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{pm}.hnorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{pm}.eh_proj.weight"] = _proj(rng, d, 2 * d)
            w[f"{pm}.shared_head.norm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{pm}.shared_head.head.weight"] = _proj(rng, v, d)
        return w

    if name == "inkling2":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        n_exp = fc["num_local_experts"]
        moe_inter = fc["moe_intermediate_size"]
        ks = fc["sconv_kernel_size"]
        gate_rank = fc["loop_config"]["gate_rank"]
        gate_layer = fc["loop_config"]["core_end"] - 1
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(fc["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
            w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
            w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, hd)
            w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, hd)
            w[f"{p}.self_attn.k_sconv.weight"] = _randn(rng, (nkv * hd, 1, ks), 1.0 / math.sqrt(ks))
            w[f"{p}.self_attn.v_sconv.weight"] = _randn(rng, (nkv * hd, 1, ks), 1.0 / math.sqrt(ks))
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.mlp.gate.weight"] = _proj(rng, n_exp, d)
            for e in range(n_exp):
                w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = _proj(rng, moe_inter, d)
                w[f"{p}.mlp.experts.{e}.up_proj.weight"] = _proj(rng, moe_inter, d)
                w[f"{p}.mlp.experts.{e}.down_proj.weight"] = _proj(rng, d, moe_inter)
            if i == gate_layer:
                w[f"{p}.mlp.loop_gate_a.weight"] = _proj(rng, gate_rank, d)
                w[f"{p}.mlp.loop_gate_b.weight"] = _proj(rng, d, gate_rank)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "gemma4":
        inter = fc["intermediate_size"]
        nh, nkv = fc["num_attention_heads"], fc["num_key_value_heads"]
        hd, ghd = fc["head_dim"], fc["global_head_dim"]
        n_layers = fc["num_hidden_layers"]
        n_shared_kv = fc["num_kv_shared_layers"]
        sw_pattern = fc["sliding_window_pattern"]
        ple_dim = fc["hidden_size_per_layer_input"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.15)
        w["model.embed_tokens_per_layer.weight"] = _randn(rng, (v, n_layers * ple_dim), 0.15)
        for i in range(n_layers):
            p = f"model.layers.{i}"
            is_global = ((i + 1) % sw_pattern) == 0
            l_hd = ghd if is_global else hd
            is_kv_shared = n_shared_kv > 0 and i >= (n_layers - n_shared_kv)
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * l_hd, d)
            w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, l_hd, zero_centered=True)
            if not is_kv_shared:
                w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * l_hd, d)
                w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, l_hd, zero_centered=True)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * l_hd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.pre_feedforward_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
            w[f"{p}.post_feedforward_layernorm.weight"] = _norm_w(rng, d, zero_centered=True)
            w[f"{p}.per_layer_input_gate.weight"] = _proj(rng, ple_dim, d)
            w[f"{p}.per_layer_projection.weight"] = _proj(rng, d, ple_dim)
            w[f"{p}.post_per_layer_input_norm.weight"] = _norm_w(rng, d, zero_centered=True)
        w["model.norm.weight"] = _norm_w(rng, d, zero_centered=True)
        return w

    if name == "llama4":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        n_exp = fc["num_local_experts"]
        moe_inter = fc["moe_intermediate_size"]
        sh_inter = fc["shared_expert_intermediate_size"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(fc["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
            w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
            w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, hd)
            w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, hd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.mlp.gate.weight"] = _proj(rng, n_exp, d)
            for e in range(n_exp):
                w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = _proj(rng, moe_inter, d)
                w[f"{p}.mlp.experts.{e}.up_proj.weight"] = _proj(rng, moe_inter, d)
                w[f"{p}.mlp.experts.{e}.down_proj.weight"] = _proj(rng, d, moe_inter)
            w[f"{p}.mlp.shared_expert.gate_proj.weight"] = _proj(rng, sh_inter, d)
            w[f"{p}.mlp.shared_expert.up_proj.weight"] = _proj(rng, sh_inter, d)
            w[f"{p}.mlp.shared_expert.down_proj.weight"] = _proj(rng, d, sh_inter)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "gpt_oss":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        n_exp = fc["num_local_experts"]
        moe_inter = fc["moe_intermediate_size"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i in range(fc["num_hidden_layers"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
            w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
            w[f"{p}.self_attn.sinks"] = _randn(rng, (nh,), 0.5)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.mlp.gate.weight"] = _proj(rng, n_exp, d)
            for e in range(n_exp):
                w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = _proj(rng, moe_inter, d)
                w[f"{p}.mlp.experts.{e}.up_proj.weight"] = _proj(rng, moe_inter, d)
                w[f"{p}.mlp.experts.{e}.down_proj.weight"] = _proj(rng, d, moe_inter)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "glm5":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        inter = fc["intermediate_size"]
        n_exp = fc["num_local_experts"]
        moe_inter = fc["moe_intermediate_size"]
        sh_inter = fc["shared_expert_intermediate_size"]
        idx_dim = fc["index_head_dim"]
        first_dense = fc["first_k_dense_replace"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i, ltype in enumerate(fc["layer_types"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
            w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
            w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
            if ltype == "sparse":
                w[f"{p}.self_attn.indexer.q_proj.weight"] = _proj(rng, idx_dim, d)
                w[f"{p}.self_attn.indexer.k_proj.weight"] = _proj(rng, idx_dim, d)
                w[f"{p}.self_attn.indexer.weights_proj.weight"] = _proj(rng, 4, d)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            if i < first_dense:
                w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
                w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
                w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
            else:
                w[f"{p}.mlp.gate.weight"] = _proj(rng, n_exp, d)
                w[f"{p}.mlp.gate.e_score_correction_bias"] = _randn(rng, (n_exp,), 0.1)
                for e in range(n_exp):
                    w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = _proj(rng, moe_inter, d)
                    w[f"{p}.mlp.experts.{e}.up_proj.weight"] = _proj(rng, moe_inter, d)
                    w[f"{p}.mlp.experts.{e}.down_proj.weight"] = _proj(rng, d, moe_inter)
                w[f"{p}.mlp.shared_expert.gate_proj.weight"] = _proj(rng, sh_inter, d)
                w[f"{p}.mlp.shared_expert.up_proj.weight"] = _proj(rng, sh_inter, d)
                w[f"{p}.mlp.shared_expert.down_proj.weight"] = _proj(rng, d, sh_inter)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    if name == "lfm2":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        inter = fc["intermediate_size"]
        k_sz = fc["conv_L_cache"]
        w["model.embed_tokens.weight"] = _randn(rng, (v, d), 0.25)
        for i, ltype in enumerate(fc["layer_types"]):
            p = f"model.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = _norm_w(rng, d)
            if ltype == "conv":
                w[f"{p}.conv.in_proj.weight"] = _proj(rng, 3 * d, d)
                w[f"{p}.conv.conv.weight"] = _randn(rng, (d, 1, k_sz), 1.0 / math.sqrt(k_sz))
                w[f"{p}.conv.out_proj.weight"] = _proj(rng, d, d)
            else:
                w[f"{p}.self_attn.q_proj.weight"] = _proj(rng, nh * hd, d)
                w[f"{p}.self_attn.k_proj.weight"] = _proj(rng, nkv * hd, d)
                w[f"{p}.self_attn.v_proj.weight"] = _proj(rng, nkv * hd, d)
                w[f"{p}.self_attn.o_proj.weight"] = _proj(rng, d, nh * hd)
                w[f"{p}.self_attn.q_norm.weight"] = _norm_w(rng, hd)
                w[f"{p}.self_attn.k_norm.weight"] = _norm_w(rng, hd)
            w[f"{p}.post_attention_layernorm.weight"] = _norm_w(rng, d)
            w[f"{p}.mlp.gate_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.up_proj.weight"] = _proj(rng, inter, d)
            w[f"{p}.mlp.down_proj.weight"] = _proj(rng, d, inter)
        w["model.norm.weight"] = _norm_w(rng, d)
        w["lm_head.weight"] = _proj(rng, v, d)
        return w

    raise ValueError(f"Unknown architecture: {name}")


def _forward_gated_deltanet(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: dict[str, Any],
    hadamard_bs: int | None = None,
) -> np.ndarray:
    """Exact GatedDeltaNet step recurrence from 16.md §4.6."""
    seq_len, _ = x.shape
    nkh = cfg["linear_num_key_heads"]
    nvh = cfg["linear_num_value_heads"]
    kd = cfg["linear_key_head_dim"]
    vd = cfg["linear_value_head_dim"]
    eps = cfg["rms_norm_eps"]

    x_in = hadamard_transform(x, hadamard_bs) if hadamard_bs else x
    q = (x_in @ w[f"{prefix}.q_proj.weight"].T).reshape(seq_len, nkh, kd)
    k = (x_in @ w[f"{prefix}.k_proj.weight"].T).reshape(seq_len, nkh, kd)
    v = (x_in @ w[f"{prefix}.v_proj.weight"].T).reshape(seq_len, nvh, vd)
    a_in = x_in @ w[f"{prefix}.a_proj.weight"].T
    b_in = x_in @ w[f"{prefix}.b_proj.weight"].T
    g_in = (x_in @ w[f"{prefix}.g_proj.weight"].T).reshape(seq_len, nvh, vd)

    if nvh != nkh:
        rep = nvh // nkh
        q = np.repeat(q, rep, axis=1)
        k = np.repeat(k, rep, axis=1)

    q = l2_normalize(q, axis=-1) / np.float32(math.sqrt(kd))
    k = l2_normalize(k, axis=-1)

    dt = softplus(a_in + w[f"{prefix}.dt_bias"][None, :])  # [T, nvh]
    decay_rate = softplus(w[f"{prefix}.A_log"])[None, :]     # [1, nvh]
    alpha = np.exp(-decay_rate * dt).astype(np.float32)      # [T, nvh]
    beta = sigmoid(b_in)                                     # [T, nvh]

    state = np.zeros((nvh, kd, vd), dtype=np.float32)
    outs = np.zeros((seq_len, nvh, vd), dtype=np.float32)
    for t in range(seq_len):
        k_t = k[t]  # [nvh, kd]
        v_t = v[t]  # [nvh, vd]
        q_t = q[t]  # [nvh, kd]
        # S_{t-1}^T k_t -> [nvh, vd]
        s_t_k = np.einsum("hkd,hk->hd", state, k_t)
        u_t = beta[t, :, None] * (v_t - s_t_k)
        # S_t = alpha_t * S_{t-1} + k_t u_t^T
        state = alpha[t, :, None, None] * state + np.einsum("hk,hd->hkd", k_t, u_t)
        # o_t = S_t^T q_t
        outs[t] = np.einsum("hkd,hk->hd", state, q_t)

    outs = rms_norm(outs, w[f"{prefix}.norm.weight"], eps, zero_centered=True)
    outs = outs * sigmoid(g_in)
    out_flat = outs.reshape(seq_len, nvh * vd)
    if hadamard_bs:
        out_flat = hadamard_transform(out_flat, hadamard_bs)
    return (out_flat @ w[f"{prefix}.out_proj.weight"].T).astype(np.float32)


def _forward_mla(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: dict[str, Any],
    absorbed: bool = True,
) -> np.ndarray:
    """DeepSeek-V2 MLA forward (absorbed W_UK/W_UV default, matching 16.md §4.8)."""
    seq_len, _ = x.shape
    nh = cfg["num_attention_heads"]
    kvlr = cfg["kv_lora_rank"]
    qn, qr, vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]

    q_lat = rms_norm(x @ w[f"{prefix}.q_a_proj.weight"].T, w[f"{prefix}.q_a_layernorm.weight"], eps)
    q_all = (q_lat @ w[f"{prefix}.q_b_proj.weight"].T).reshape(seq_len, nh, qn + qr)
    q_nope, q_rope = q_all[:, :, :qn], q_all[:, :, qn:]

    kv_a = x @ w[f"{prefix}.kv_a_proj_with_mqa.weight"].T
    c_kv = rms_norm(kv_a[:, :kvlr], w[f"{prefix}.kv_a_layernorm.weight"], eps)  # [T, kvlr]
    k_rope = kv_a[:, kvlr:].reshape(seq_len, 1, qr)

    q_rope = apply_rope(q_rope, theta)
    k_rope = apply_rope(k_rope, theta)

    kv_b = w[f"{prefix}.kv_b_proj.weight"].reshape(nh, qn + vd, kvlr)
    w_uk = kv_b[:, :qn, :]   # [nh, qn, kvlr]
    w_uv = kv_b[:, qn:, :]   # [nh, vd, kvlr]

    scale = np.float32(1.0 / math.sqrt(qn + qr))
    mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)

    if absorbed:
        # Absorb W_UK into Q: q_C[h] = q_nope[h] @ W_UK[h] -> [nh, T, kvlr]
        q_c = np.einsum("thn,hnr->htr", q_nope, w_uk)
        scores_nope = q_c @ c_kv.T  # [nh, T, T]
        q_rt = np.transpose(q_rope, (1, 0, 2))
        k_rt = np.transpose(np.repeat(k_rope, nh, axis=1), (1, 2, 0))
        scores_rope = q_rt @ k_rt
        scores = (scores_nope + scores_rope) * scale
        scores = np.where(mask[None, :, :], np.float32(-1e9), scores)
        probs = softmax(scores, axis=-1)
        attn_lat = probs @ c_kv  # [nh, T, kvlr]
        # Absorb W_UV into O: out[h] = attn_lat[h] @ W_UV[h]^T
        out = np.einsum("htr,hvr->thv", attn_lat, w_uv)
    else:
        k_nope = np.einsum("tr,hnr->thn", c_kv, w_uk)
        v_full = np.einsum("tr,hvr->thv", c_kv, w_uv)
        q_full = np.concatenate([q_nope, q_rope], axis=-1)
        k_full = np.concatenate([k_nope, np.repeat(k_rope, nh, axis=1)], axis=-1)
        out = sdpa(q_full, k_full, v_full, scale=float(scale), causal=True)

    return (out.reshape(seq_len, nh * vd) @ w[f"{prefix}.o_proj.weight"].T).astype(np.float32)


def _forward_mamba2_mixer(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Exact Mamba-2 SSD recurrence + causal depthwise conv1d + gated RMSNorm."""
    seq_len, _ = x.shape
    d_inner = cfg["expand"] * cfg["hidden_size"]
    nh, hd = cfg["num_heads"], cfg["head_dim"]
    ds, dc, ng = cfg["state_size"], cfg["conv_kernel"], cfg["n_groups"]
    eps = cfg["rms_norm_eps"]

    proj = x @ w[f"{prefix}.in_proj.weight"].T
    z = proj[:, :d_inner]
    d_conv_in = d_inner + 2 * ng * ds
    xbc = proj[:, d_inner : d_inner + d_conv_in]
    dt_raw = proj[:, d_inner + d_conv_in :]

    # Causal 1D depthwise convolution
    conv_w = w[f"{prefix}.conv1d.weight"][:, 0, :]  # [d_conv_in, dc]
    conv_b = w[f"{prefix}.conv1d.bias"]
    padded = np.pad(xbc, ((dc - 1, 0), (0, 0)), mode="constant")
    xbc_conv = np.zeros_like(xbc)
    for k in range(dc):
        xbc_conv += padded[k : k + seq_len] * conv_w[None, :, k]
    xbc_conv = silu(xbc_conv + conv_b[None, :])

    x_ssm = xbc_conv[:, :d_inner].reshape(seq_len, nh, hd)
    b_ssm = xbc_conv[:, d_inner : d_inner + ng * ds].reshape(seq_len, ng, ds)
    c_ssm = xbc_conv[:, d_inner + ng * ds :].reshape(seq_len, ng, ds)
    if ng != nh:
        rep = nh // ng
        b_ssm = np.repeat(b_ssm, rep, axis=1)
        c_ssm = np.repeat(c_ssm, rep, axis=1)

    dt = softplus(dt_raw + w[f"{prefix}.dt_bias"][None, :])  # [T, nh]
    a = -np.exp(w[f"{prefix}.A_log"])                        # [nh]
    d_skip = w[f"{prefix}.D"]                                # [nh]

    state = np.zeros((nh, hd, ds), dtype=np.float32)
    y = np.zeros((seq_len, nh, hd), dtype=np.float32)
    for t in range(seq_len):
        da = np.exp(dt[t] * a)[:, None, None]
        dbx = np.einsum("h,hp,hs->hps", dt[t], x_ssm[t], b_ssm[t])
        state = da * state + dbx
        y[t] = np.einsum("hps,hs->hp", state, c_ssm[t]) + d_skip[:, None] * x_ssm[t]

    y_flat = y.reshape(seq_len, d_inner) * silu(z)
    y_norm = rms_norm(y_flat, w[f"{prefix}.norm.weight"], eps)
    return (y_norm @ w[f"{prefix}.out_proj.weight"].T).astype(np.float32)


def _dense_swiglu(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    swiglu_limit: float | None = None,
    hadamard_bs: int | None = None,
) -> np.ndarray:
    x_in = hadamard_transform(x, hadamard_bs) if hadamard_bs else x
    gate = silu(x_in @ w[f"{prefix}.gate_proj.weight"].T)
    up = x_in @ w[f"{prefix}.up_proj.weight"].T
    if swiglu_limit is not None:
        lim = np.float32(swiglu_limit)
        act = np.clip(gate, -lim, lim) * np.clip(up, -lim, lim)
    else:
        act = gate * up
    if hadamard_bs:
        act = hadamard_transform(act, hadamard_bs)
    return (act @ w[f"{prefix}.down_proj.weight"].T).astype(np.float32)


def _forward_moe(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: dict[str, Any],
    n_shared: int = 0,
    router: str = "softmax",
    swiglu_limit: float | None = None,
) -> np.ndarray:
    seq_len, h_dim = x.shape
    k_top = cfg["num_experts_per_tok"]
    normalize = cfg.get("norm_topk_prob", True)
    scaling = np.float32(cfg.get("routed_scaling_factor", 1.0))

    logits = x @ w[f"{prefix}.gate.weight"].T  # [T, n_exp]
    bias = w.get(f"{prefix}.gate.e_score_correction_bias")
    out = np.zeros((seq_len, h_dim), dtype=np.float32)

    for t in range(seq_len):
        tok_x = x[t : t + 1]
        tl = logits[t]
        if router == "sigmoid_bias":
            raw = sigmoid(tl)
            sel = raw + bias if bias is not None else raw
            order = np.argsort(-sel, kind="stable")[:k_top]
            weights = raw[order].copy()
        else:
            probs = softmax(tl, axis=-1)
            order = np.argsort(-probs, kind="stable")[:k_top]
            weights = probs[order].copy()
        if normalize:
            s = float(np.sum(weights))
            if s > 1e-20:
                weights = (weights / np.float32(s)).astype(np.float32)
        if abs(float(scaling) - 1.0) > 1e-7:
            weights = (weights * scaling).astype(np.float32)
        for exp_id, rw in zip(order, weights):
            exp_out = _dense_swiglu(tok_x, w, f"{prefix}.experts.{int(exp_id)}", swiglu_limit=swiglu_limit)
            out[t] += rw * exp_out[0]

    if n_shared > 0 and f"{prefix}.shared_expert.gate_proj.weight" in w:
        out += _dense_swiglu(x, w, f"{prefix}.shared_expert", swiglu_limit=swiglu_limit)
    return out.astype(np.float32)


def _forward_short_conv(x: np.ndarray, w: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    _, h_dim = x.shape
    proj = x @ w[f"{prefix}.in_proj.weight"].T
    b_gate = proj[:, :h_dim]
    c_gate = proj[:, h_dim : 2 * h_dim]
    x_in = proj[:, 2 * h_dim : 3 * h_dim]
    conv_out = causal_conv1d(b_gate * x_in, w[f"{prefix}.conv.weight"])
    y = c_gate * conv_out
    return (y @ w[f"{prefix}.out_proj.weight"].T).astype(np.float32)


def _forward_learned_sparse(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: dict[str, Any],
) -> np.ndarray:
    seq_len, _ = x.shape
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    theta = cfg["rope_theta"]
    top_k = cfg["index_topk"]

    q = apply_rope((x @ w[f"{prefix}.q_proj.weight"].T).reshape(seq_len, nh, hd), theta)
    k = apply_rope((x @ w[f"{prefix}.k_proj.weight"].T).reshape(seq_len, nkv, hd), theta)
    v = (x @ w[f"{prefix}.v_proj.weight"].T).reshape(seq_len, nkv, hd)

    if top_k == 0 or top_k >= seq_len:
        attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True)
        return (attn.reshape(seq_len, nh * hd) @ w[f"{prefix}.o_proj.weight"].T).astype(np.float32)

    iq = x @ w[f"{prefix}.indexer.q_proj.weight"].T  # [T, idx_dim]
    ik = x @ w[f"{prefix}.indexer.k_proj.weight"].T  # [T, idx_dim]
    iw = x @ w[f"{prefix}.indexer.weights_proj.weight"].T  # [T, n_ih]
    n_ih = iw.shape[1]
    ih_d = iq.shape[1] // n_ih
    scale = np.float32(1.0 / math.sqrt(hd))
    rep = nh // nkv

    attn_out = np.zeros((seq_len, nh, hd), dtype=np.float32)
    for t in range(seq_len):
        iq_t = iq[t].reshape(n_ih, ih_d)
        ik_s = ik[: t + 1].reshape(t + 1, n_ih, ih_d)
        dots = np.maximum(np.einsum("hd,shd->sh", iq_t, ik_s), np.float32(0.0))
        scores_idx = dots @ iw[t]  # [t+1]
        if top_k < t + 1:
            # Stable descending sort with smaller-index tiebreak
            order = np.argsort(-scores_idx, kind="stable")[:top_k]
            cands = np.sort(order)
        else:
            cands = np.arange(t + 1)

        k_sel = np.repeat(k[cands], rep, axis=1)  # [C, nh, hd]
        v_sel = np.repeat(v[cands], rep, axis=1)  # [C, nh, hd]
        # q[t]: [nh, hd], k_sel: [C, nh, hd]
        att_sc = np.einsum("hd,chd->hc", q[t], k_sel) * scale
        probs = softmax(att_sc, axis=-1)
        attn_out[t] = np.einsum("hc,chd->hd", probs, v_sel)

    return (attn_out.reshape(seq_len, nh * hd) @ w[f"{prefix}.o_proj.weight"].T).astype(np.float32)


def forward_pure(
    name: str,
    cfg: dict[str, Any],
    w: dict[str, np.ndarray],
    input_ids: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Run exact FP32 reference forward pass.

    Returns (logits [1, T, vocab_size], bert_embedding_dict_or_None).
    """
    ids = input_ids[0]
    seq_len = ids.shape[0]

    if name == "llama":
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]
        h = w["model.embed_tokens.weight"][ids]
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps)
            q = apply_rope((xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd), theta)
            k = apply_rope((xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd), theta)
            v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
            attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True)
            h = h + attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T

            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps)
            gate = silu(xm @ w[f"{p}.mlp.gate_proj.weight"].T)
            up = xm @ w[f"{p}.mlp.up_proj.weight"].T
            h = h + (gate * up) @ w[f"{p}.mlp.down_proj.weight"].T
        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name in ("gemma2", "gemma3"):
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        eps = cfg["rms_norm_eps"]
        scale = 1.0 / math.sqrt(cfg["query_pre_attn_scalar"])
        attn_cap = cfg.get("attn_logit_softcapping")
        final_cap = cfg.get("final_logit_softcapping")
        sw_pattern = cfg.get("sliding_window_pattern", 2)
        h = w["model.embed_tokens.weight"][ids] * np.float32(math.sqrt(cfg["hidden_size"]))
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            is_global = ((i + 1) % sw_pattern) == 0
            window = None if is_global else cfg["sliding_window"]
            theta = cfg["rope_theta"] if (name == "gemma2" or is_global) else cfg["rope_local_base_freq"]

            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps, zero_centered=True)
            q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd)
            k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd)
            v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
            if name == "gemma3":
                q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps, zero_centered=True)
                k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps, zero_centered=True)
            q = apply_rope(q, theta)
            k = apply_rope(k, theta)
            attn = sdpa(q, k, v, scale=scale, causal=True, window=window, attn_softcap=attn_cap)
            attn_out = attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            attn_out = rms_norm(attn_out, w[f"{p}.post_attention_layernorm.weight"], eps, zero_centered=True)
            h = h + attn_out

            xm = rms_norm(h, w[f"{p}.pre_feedforward_layernorm.weight"], eps, zero_centered=True)
            gate = gelu_tanh(xm @ w[f"{p}.mlp.gate_proj.weight"].T)
            up = xm @ w[f"{p}.mlp.up_proj.weight"].T
            mlp_out = (gate * up) @ w[f"{p}.mlp.down_proj.weight"].T
            mlp_out = rms_norm(mlp_out, w[f"{p}.post_feedforward_layernorm.weight"], eps, zero_centered=True)
            h = h + mlp_out
        h = rms_norm(h, w["model.norm.weight"], eps, zero_centered=True)
        logits = h @ w["model.embed_tokens.weight"].T
        if final_cap is not None:
            c = np.float32(final_cap)
            logits = c * np.tanh(logits / c)
        return logits[None, :, :].astype(np.float32), None

    if name == "qwen3_next":
        nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]
        interval = cfg["full_attention_interval"]
        rope_dim = int(hd * cfg["partial_rotary_factor"])
        h = w["model.embed_tokens.weight"][ids]
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps, zero_centered=True)
            if (i + 1) % interval == 0:
                q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd)
                k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd)
                v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
                q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps, zero_centered=True)
                k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps, zero_centered=True)
                q = apply_rope(q, theta, rope_dim=rope_dim)
                k = apply_rope(k, theta, rope_dim=rope_dim)
                attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True).reshape(seq_len, nh * hd)
                attn = attn * sigmoid(xn @ w[f"{p}.self_attn.g_proj.weight"].T)
                h = h + attn @ w[f"{p}.self_attn.o_proj.weight"].T
            else:
                h = h + _forward_gated_deltanet(xn, w, f"{p}.linear_attn", cfg)

            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps, zero_centered=True)
            gate = silu(xm @ w[f"{p}.mlp.gate_proj.weight"].T)
            up = xm @ w[f"{p}.mlp.up_proj.weight"].T
            h = h + (gate * up) @ w[f"{p}.mlp.down_proj.weight"].T
        h = rms_norm(h, w["model.norm.weight"], eps, zero_centered=True)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "deepseek_v2":
        eps = cfg["rms_norm_eps"]
        h = w["model.embed_tokens.weight"][ids]
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps)
            h = h + _forward_mla(xn, w, f"{p}.self_attn", cfg, absorbed=True)
            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps)
            gate = silu(xm @ w[f"{p}.mlp.gate_proj.weight"].T)
            up = xm @ w[f"{p}.mlp.up_proj.weight"].T
            h = h + (gate * up) @ w[f"{p}.mlp.down_proj.weight"].T
        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "mamba2":
        eps = cfg["rms_norm_eps"]
        h = w["backbone.embeddings.weight"][ids]
        for i in range(cfg["num_hidden_layers"]):
            p = f"backbone.layers.{i}"
            xn = rms_norm(h, w[f"{p}.norm.weight"], eps)
            h = h + _forward_mamba2_mixer(xn, w, f"{p}.mixer", cfg)
        h = rms_norm(h, w["backbone.norm_f.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "bert":
        nh = cfg["num_attention_heads"]
        hd = cfg["hidden_size"] // nh
        eps = cfg["layer_norm_eps"]
        pos_ids = np.arange(seq_len, dtype=np.int64)
        type_ids = np.zeros(seq_len, dtype=np.int64)
        h = (
            w["bert.embeddings.word_embeddings.weight"][ids]
            + w["bert.embeddings.position_embeddings.weight"][pos_ids]
            + w["bert.embeddings.token_type_embeddings.weight"][type_ids]
        )
        h = layer_norm(h, w["bert.embeddings.LayerNorm.weight"], w["bert.embeddings.LayerNorm.bias"], eps)
        for i in range(cfg["num_hidden_layers"]):
            p = f"bert.encoder.layer.{i}"
            q = (h @ w[f"{p}.attention.self.query.weight"].T + w[f"{p}.attention.self.query.bias"]).reshape(seq_len, nh, hd)
            k = (h @ w[f"{p}.attention.self.key.weight"].T + w[f"{p}.attention.self.key.bias"]).reshape(seq_len, nh, hd)
            v = (h @ w[f"{p}.attention.self.value.weight"].T + w[f"{p}.attention.self.value.bias"]).reshape(seq_len, nh, hd)
            attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=False).reshape(seq_len, nh * hd)
            attn_out = attn @ w[f"{p}.attention.output.dense.weight"].T + w[f"{p}.attention.output.dense.bias"]
            h = layer_norm(
                h + attn_out,
                w[f"{p}.attention.output.LayerNorm.weight"],
                w[f"{p}.attention.output.LayerNorm.bias"],
                eps,
            )
            inter = gelu_exact(h @ w[f"{p}.intermediate.dense.weight"].T + w[f"{p}.intermediate.dense.bias"])
            ffn_out = inter @ w[f"{p}.output.dense.weight"].T + w[f"{p}.output.dense.bias"]
            h = layer_norm(
                h + ffn_out,
                w[f"{p}.output.LayerNorm.weight"],
                w[f"{p}.output.LayerNorm.bias"],
                eps,
            )

        cls_emb = l2_normalize(h[0:1], axis=-1).astype(np.float32)
        mean_emb = l2_normalize(np.mean(h, axis=0, keepdims=True), axis=-1).astype(np.float32)
        emb_payload = {
            "pooling": "mean",
            "normalized": True,
            "shape": list(mean_emb.shape),
            "dtype": "f32",
            "embedding": mean_emb.tolist(),
            "cls_embedding": cls_emb.tolist(),
            "mean_embedding": mean_emb.tolist(),
        }

        t = gelu_exact(h @ w["cls.predictions.transform.dense.weight"].T + w["cls.predictions.transform.dense.bias"])
        t = layer_norm(
            t,
            w["cls.predictions.transform.LayerNorm.weight"],
            w["cls.predictions.transform.LayerNorm.bias"],
            eps,
        )
        logits = t @ w["bert.embeddings.word_embeddings.weight"].T + w["cls.predictions.bias"]
        return logits[None, :, :].astype(np.float32), emb_payload

    fc = _flat_cfg(cfg)

    if name == "bonsai25":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        eps, theta = fc["rms_norm_eps"], fc["rope_theta"]
        interval = fc["full_attention_interval"]
        rope_dim = int(round(hd * fc["partial_rotary_factor"]))
        hbs = fc["hadamard"]["block_size"] if fc["hadamard"].get("apply_to_activations") else None
        h = w["model.embed_tokens.weight"][ids]
        for i in range(fc["num_hidden_layers"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps, zero_centered=True)
            if (i + 1) % interval == 0:
                xh = hadamard_transform(xn, hbs) if hbs else xn
                q = (xh @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd)
                k = (xh @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd)
                v = (xh @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
                q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps, zero_centered=True)
                k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps, zero_centered=True)
                q = apply_rope(q, theta, rope_dim=rope_dim)
                k = apply_rope(k, theta, rope_dim=rope_dim)
                attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True).reshape(seq_len, nh * hd)
                attn = attn * sigmoid(xh @ w[f"{p}.self_attn.g_proj.weight"].T)
                if hbs:
                    attn = hadamard_transform(attn, hbs)
                h = h + attn @ w[f"{p}.self_attn.o_proj.weight"].T
            else:
                h = h + _forward_gated_deltanet(xn, w, f"{p}.linear_attn", fc, hadamard_bs=hbs)

            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps, zero_centered=True)
            h = h + _dense_swiglu(xm, w, f"{p}.mlp", hadamard_bs=hbs)
        h = rms_norm(h, w["model.norm.weight"], eps, zero_centered=True)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "inkling2":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        eps, theta = fc["rms_norm_eps"], fc["rope_theta"]
        sw = fc["sliding_window"]
        local_set = set(fc["local_layer_ids"])
        ls = fc["loop_config"]
        core_start, core_end, num_passes = ls["core_start"], ls["core_end"], ls["num_passes"]
        gate_layer = core_end - 1

        def run_layer(i: int, cur_h: np.ndarray) -> np.ndarray:
            p = f"model.layers.{i}"
            window = sw if i in local_set else None
            xn = rms_norm(cur_h, w[f"{p}.input_layernorm.weight"], eps)
            q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd)
            q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps)
            k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T)
            v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T)
            k = causal_conv1d(k, w[f"{p}.self_attn.k_sconv.weight"]).reshape(seq_len, nkv, hd)
            v = causal_conv1d(v, w[f"{p}.self_attn.v_sconv.weight"]).reshape(seq_len, nkv, hd)
            k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps)
            q = apply_rope(q, theta)
            k = apply_rope(k, theta)
            attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True, window=window)
            cur_h = cur_h + attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            xm = rms_norm(cur_h, w[f"{p}.post_attention_layernorm.weight"], eps)
            return cur_h + _forward_moe(xm, w, f"{p}.mlp", fc)

        h = w["model.embed_tokens.weight"][ids]
        for i in range(core_start):
            h = run_layer(i, h)
        for _ in range(num_passes):
            h_in = h.copy()
            for i in range(core_start, core_end):
                h = run_layer(i, h)
            z = h @ w[f"model.layers.{gate_layer}.mlp.loop_gate_a.weight"].T
            g = z @ w[f"model.layers.{gate_layer}.mlp.loop_gate_b.weight"].T
            gw = sigmoid(g)
            h = gw * h + (np.float32(1.0) - gw) * h_in
        for i in range(core_end, fc["num_hidden_layers"]):
            h = run_layer(i, h)

        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "gemma4":
        nh, nkv = fc["num_attention_heads"], fc["num_key_value_heads"]
        hd, ghd = fc["head_dim"], fc["global_head_dim"]
        eps = fc["rms_norm_eps"]
        n_layers = fc["num_hidden_layers"]
        n_shared_kv = fc["num_kv_shared_layers"]
        sw_pattern = fc["sliding_window_pattern"]
        ple_dim = fc["hidden_size_per_layer_input"]
        rope_dim = int(round(hd * fc["partial_rotary_factor"]))
        inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))

        h = w["model.embed_tokens.weight"][ids] * np.float32(math.sqrt(fc["hidden_size"]))
        last_sliding: tuple[np.ndarray, np.ndarray, int] | None = None
        last_global: tuple[np.ndarray, np.ndarray, int] | None = None

        for i in range(n_layers):
            p = f"model.layers.{i}"
            is_global = ((i + 1) % sw_pattern) == 0
            window = None if is_global else fc["sliding_window"]
            l_hd = ghd if is_global else hd
            is_kv_shared = n_shared_kv > 0 and i >= (n_layers - n_shared_kv)

            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps, zero_centered=True)
            q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, l_hd)
            q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps, zero_centered=True)

            cached = (last_global if is_global else last_sliding) if is_kv_shared else None
            if cached is not None and cached[2] == l_hd:
                if is_global:
                    q = apply_rope(q, fc["rope_theta"], rope_dim=rope_dim)
                else:
                    q = apply_rope(q, fc["rope_local_base_freq"])
                k, v = cached[0], cached[1]
            else:
                k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, l_hd)
                v = k.copy()
                k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps, zero_centered=True)
                if is_global:
                    q = apply_rope(q, fc["rope_theta"], rope_dim=rope_dim)
                    k = apply_rope(k, fc["rope_theta"], rope_dim=rope_dim)
                else:
                    q = apply_rope(q, fc["rope_local_base_freq"])
                    k = apply_rope(k, fc["rope_local_base_freq"])
                if is_global:
                    last_global = (k, v, l_hd)
                else:
                    last_sliding = (k, v, l_hd)

            attn = sdpa(q, k, v, scale=1.0 / math.sqrt(l_hd), causal=True, window=window)
            attn_out = attn.reshape(seq_len, nh * l_hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            attn_out = rms_norm(attn_out, w[f"{p}.post_attention_layernorm.weight"], eps, zero_centered=True)
            h = h + attn_out

            xm = rms_norm(h, w[f"{p}.pre_feedforward_layernorm.weight"], eps, zero_centered=True)
            gate = gelu_tanh(xm @ w[f"{p}.mlp.gate_proj.weight"].T)
            up = xm @ w[f"{p}.mlp.up_proj.weight"].T
            mlp_out = (gate * up) @ w[f"{p}.mlp.down_proj.weight"].T
            mlp_out = rms_norm(mlp_out, w[f"{p}.post_feedforward_layernorm.weight"], eps, zero_centered=True)
            h = h + mlp_out

            e_raw = w["model.embed_tokens_per_layer.weight"][ids, i * ple_dim : (i + 1) * ple_dim]
            gated_e = gelu_tanh(h @ w[f"{p}.per_layer_input_gate.weight"].T) * e_raw
            e_proj = gated_e @ w[f"{p}.per_layer_projection.weight"].T
            e_proj = rms_norm(e_proj, w[f"{p}.post_per_layer_input_norm.weight"], eps, zero_centered=True)
            h = (h + e_proj) * inv_sqrt2

        h = rms_norm(h, w["model.norm.weight"], eps, zero_centered=True)
        logits = h @ w["model.embed_tokens.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "llama4":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        eps, theta = fc["rms_norm_eps"], fc["rope_theta"]
        chunk_sz = fc["attention_chunk_size"]
        no_rope = fc["no_rope_layers"]
        a_scale, f_scale = np.float32(fc["attn_scale"]), np.float32(fc["floor_scale"])
        t_idx = np.arange(seq_len, dtype=np.float32)
        temp_mult = (
            np.float32(1.0)
            + np.maximum(np.floor(np.log(np.maximum(t_idx / f_scale, np.float32(1.0)))), np.float32(0.0))
            * a_scale
        )[:, None, None]

        h = w["model.embed_tokens.weight"][ids]
        for i in range(fc["num_hidden_layers"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps)
            q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd)
            k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd)
            v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
            q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps)
            k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps)
            if no_rope[i] != 0:
                q = apply_rope(q, theta)
                k = apply_rope(k, theta)
            q = (q * temp_mult).astype(np.float32)
            attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True, chunk_size=chunk_sz)
            h = h + attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps)
            h = h + _forward_moe(xm, w, f"{p}.mlp", fc, n_shared=fc["n_shared_experts"])
        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "gpt_oss":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        eps, theta = fc["rms_norm_eps"], fc["rope_theta"]
        sw = fc["sliding_window"]
        lim = fc["swiglu_limit"]
        h = w["model.embed_tokens.weight"][ids]
        for i, ltype in enumerate(fc["layer_types"]):
            p = f"model.layers.{i}"
            window = sw if ltype == "sliding_attention" else None
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps)
            q = apply_rope((xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd), theta)
            k = apply_rope((xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd), theta)
            v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
            attn = sdpa(
                q,
                k,
                v,
                scale=1.0 / math.sqrt(hd),
                causal=True,
                window=window,
                sinks=w[f"{p}.self_attn.sinks"],
            )
            h = h + attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps)
            h = h + _forward_moe(xm, w, f"{p}.mlp", fc, swiglu_limit=lim)
        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "glm5":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        eps, theta = fc["rms_norm_eps"], fc["rope_theta"]
        first_dense = fc["first_k_dense_replace"]
        h = w["model.embed_tokens.weight"][ids]
        for i, ltype in enumerate(fc["layer_types"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps)
            if ltype == "sparse":
                h = h + _forward_learned_sparse(xn, w, f"{p}.self_attn", fc)
            else:
                q = apply_rope((xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd), theta)
                k = apply_rope((xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd), theta)
                v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
                attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True)
                h = h + attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps)
            if i < first_dense:
                h = h + _dense_swiglu(xm, w, f"{p}.mlp")
            else:
                h = h + _forward_moe(xm, w, f"{p}.mlp", fc, n_shared=fc["n_shared_experts"], router="sigmoid_bias")
        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    if name == "lfm2":
        nh, nkv, hd = fc["num_attention_heads"], fc["num_key_value_heads"], fc["head_dim"]
        eps, theta = fc["rms_norm_eps"], fc["rope_theta"]
        h = w["model.embed_tokens.weight"][ids]
        for i, ltype in enumerate(fc["layer_types"]):
            p = f"model.layers.{i}"
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], eps)
            if ltype == "conv":
                h = h + _forward_short_conv(xn, w, f"{p}.conv")
            else:
                q = (xn @ w[f"{p}.self_attn.q_proj.weight"].T).reshape(seq_len, nh, hd)
                k = (xn @ w[f"{p}.self_attn.k_proj.weight"].T).reshape(seq_len, nkv, hd)
                v = (xn @ w[f"{p}.self_attn.v_proj.weight"].T).reshape(seq_len, nkv, hd)
                q = rms_norm(q, w[f"{p}.self_attn.q_norm.weight"], eps)
                k = rms_norm(k, w[f"{p}.self_attn.k_norm.weight"], eps)
                q = apply_rope(q, theta)
                k = apply_rope(k, theta)
                attn = sdpa(q, k, v, scale=1.0 / math.sqrt(hd), causal=True)
                h = h + attn.reshape(seq_len, nh * hd) @ w[f"{p}.self_attn.o_proj.weight"].T
            xm = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], eps)
            h = h + _dense_swiglu(xm, w, f"{p}.mlp")
        h = rms_norm(h, w["model.norm.weight"], eps)
        logits = h @ w["lm_head.weight"].T
        return logits[None, :, :].astype(np.float32), None

    raise ValueError(f"Unknown architecture: {name}")


# ---------------------------------------------------------------------------
# PyTorch / HuggingFace mode (when torch + transformers + safetensors exist)
# ---------------------------------------------------------------------------


def generate_torch_arch(name: str, cfg: dict[str, Any], out_dir: Path, ids: np.ndarray) -> tuple[np.ndarray, dict[str, Any] | None]:
    import torch
    import transformers
    from safetensors.torch import save_file

    torch.manual_seed(SEED)
    hf_cfg = transformers.AutoConfig.for_model(**cfg)
    if getattr(hf_cfg, "is_encoder_decoder", False) or cfg.get("is_decoder") is False:
        model = transformers.AutoModelForMaskedLM.from_config(hf_cfg).eval().float()
    else:
        model = transformers.AutoModelForCausalLM.from_config(hf_cfg).eval().float()

    t_ids = torch.from_numpy(ids.astype(np.int64))
    with torch.no_grad():
        if name == "bert":
            out = model(t_ids, output_hidden_states=True)
            h = out.hidden_states[-1][0].cpu().numpy().astype(np.float32)
            cls_emb = l2_normalize(h[0:1], axis=-1)
            mean_emb = l2_normalize(np.mean(h, axis=0, keepdims=True), axis=-1)
            emb_payload = {
                "pooling": "mean",
                "normalized": True,
                "shape": list(mean_emb.shape),
                "dtype": "f32",
                "embedding": mean_emb.tolist(),
                "cls_embedding": cls_emb.tolist(),
                "mean_embedding": mean_emb.tolist(),
            }
            logits = out.logits.cpu().numpy().astype(np.float32)
        else:
            out = model(t_ids, use_cache=False)
            logits = out.logits.cpu().numpy().astype(np.float32)
            emb_payload = None

    state = {k: v.detach().cpu().contiguous().float() for k, v in model.state_dict().items()}
    save_file(state, str(out_dir / "model.safetensors"))
    return logits, emb_payload


# ---------------------------------------------------------------------------
# Manifest & Fixture I/O
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_manifest(arch_dir: Path) -> None:
    lines = []
    for p in sorted(arch_dir.iterdir()):
        if p.is_file() and p.name != "manifest.sha256":
            lines.append(f"{sha256_file(p)}  {p.name}")
    (arch_dir / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_fixtures(
    mode: str,
    fixtures_dir: Path,
    include_latest: bool = False,
    latest_only: bool = False,
) -> None:
    use_torch = False
    if mode == "torch":
        use_torch = True
    elif mode == "auto":
        try:
            import safetensors.torch  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401

            use_torch = True
        except ImportError:
            use_torch = False

    fixtures_dir.mkdir(parents=True, exist_ok=True)
    input_ids = np.arange(1, SEQ_LEN + 1, dtype=np.int64)[None, :]

    targets: list[tuple[str, dict[str, Any], bool]] = []
    if not latest_only:
        for name, cfg in ARCHS.items():
            # Preserve already-frozen original 7 fixture directories when generating latest fixtures.
            if include_latest and (fixtures_dir / name / "manifest.sha256").is_file():
                continue
            targets.append((name, cfg, use_torch))
    if include_latest or latest_only:
        for name, cfg in LATEST_ARCHS.items():
            targets.append((name, cfg, False))

    for name, cfg, arch_use_torch in targets:
        arch_dir = fixtures_dir / name
        arch_dir.mkdir(parents=True, exist_ok=True)
        write_json(arch_dir / "config.json", cfg)
        write_json(arch_dir / "arch_spec.json", build_arch_spec(name, cfg))
        write_json(arch_dir / "input_ids.json", input_ids.tolist())

        if arch_use_torch:
            logits, emb_payload = generate_torch_arch(name, cfg, arch_dir, input_ids)
        else:
            weights = build_weights_pure(name, cfg)
            save_safetensors(weights, arch_dir / "model.safetensors")
            logits, emb_payload = forward_pure(name, cfg, weights, input_ids)

        if not np.all(np.isfinite(logits)):
            raise RuntimeError(f"{name}: non-finite reference logits produced")

        logits_f32 = np.ascontiguousarray(logits, dtype="<f4")
        (arch_dir / "ref_logits.bin").write_bytes(logits_f32.tobytes())
        write_json(
            arch_dir / "ref_logits.json",
            {
                "arch": name,
                "dtype": "f32",
                "shape": list(logits_f32.shape),
                "logits": logits_f32.tolist(),
            },
        )
        if emb_payload is not None:
            write_json(arch_dir / "ref_embedding.json", emb_payload)

        write_manifest(arch_dir)
        print(f"generated {name} ({'torch' if arch_use_torch else 'pure'}): logits shape={list(logits_f32.shape)}")


def verify_fixtures(fixtures_dir: Path, require_latest: bool = False) -> int:
    required_files = {
        "model.safetensors",
        "config.json",
        "arch_spec.json",
        "input_ids.json",
        "ref_logits.bin",
        "ref_logits.json",
        "manifest.sha256",
    }
    errors: list[str] = []

    to_verify = list(ARCHS)
    for name in LATEST_ARCHS:
        if require_latest or (fixtures_dir / name).is_dir():
            to_verify.append(name)

    for name in to_verify:
        arch_dir = fixtures_dir / name
        if not arch_dir.is_dir():
            errors.append(f"{name}: missing directory {arch_dir}")
            continue

        manifest_path = arch_dir / "manifest.sha256"
        if not manifest_path.is_file():
            errors.append(f"{name}: missing manifest.sha256")
            continue

        expected_hashes: dict[str, str] = {}
        for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            parts = raw_line.split("  ", 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                errors.append(f"{name}: malformed manifest line {line_no}: {raw_line!r}")
                continue
            expected_hashes[parts[1]] = parts[0]

        actual_files = {p.name for p in arch_dir.iterdir() if p.is_file() and p.name != "manifest.sha256"}
        expected_set = set(expected_hashes)
        req = set(required_files) - {"manifest.sha256"}
        if name == "bert":
            req.add("ref_embedding.json")

        missing_req = sorted(req - actual_files)
        if missing_req:
            errors.append(f"{name}: missing required files {missing_req}")
        if actual_files != expected_set:
            errors.append(
                f"{name}: file set mismatch actual={sorted(actual_files)} vs manifest={sorted(expected_set)}"
            )

        for fname, digest in sorted(expected_hashes.items()):
            fpath = arch_dir / fname
            if not fpath.is_file():
                errors.append(f"{name}: missing manifested file {fname}")
                continue
            got = sha256_file(fpath)
            if got != digest:
                errors.append(f"{name}:{fname}: sha256 mismatch {got} != {digest}")

        try:
            tensors = load_safetensors(arch_dir / "model.safetensors")
            if not tensors:
                errors.append(f"{name}: empty safetensors")
            ref_json = json.loads((arch_dir / "ref_logits.json").read_text(encoding="utf-8"))
            ref_arr = np.asarray(ref_json["logits"], dtype=np.float32)
            bin_arr = np.frombuffer((arch_dir / "ref_logits.bin").read_bytes(), dtype="<f4").reshape(ref_json["shape"])
            if not np.array_equal(ref_arr, bin_arr):
                errors.append(f"{name}: ref_logits.bin != ref_logits.json")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: structural validation failed: {exc}")

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print("ALL_FIXTURES_VERIFIED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and verify G2 golden fixtures.")
    parser.add_argument(
        "--mode",
        choices=("auto", "pure", "torch"),
        default="auto",
        help="Weight/reference generation backend (default: auto).",
    )
    parser.add_argument("--verify", action="store_true", help="Verify all fixtures against manifest.sha256.")
    parser.add_argument(
        "--include-latest",
        action="store_true",
        help="Also generate/verify the 7 latest architectures (preserving frozen ARCHS).",
    )
    parser.add_argument(
        "--latest-only",
        action="store_true",
        help="Only generate the 7 latest architectures.",
    )
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES_DIR, help="Fixture output directory.")
    args = parser.parse_args()

    if args.verify:
        return verify_fixtures(args.fixtures_dir, require_latest=args.include_latest)

    generate_fixtures(
        args.mode,
        args.fixtures_dir,
        include_latest=args.include_latest,
        latest_only=args.latest_only,
    )
    return verify_fixtures(
        args.fixtures_dir,
        require_latest=(args.include_latest or args.latest_only),
    )


if __name__ == "__main__":
    raise SystemExit(main())
