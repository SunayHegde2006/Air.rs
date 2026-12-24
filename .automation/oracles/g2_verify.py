#!/usr/bin/env python3
"""G2 Numerics Oracle verifier for Air.rs v2.0.0 (16.md §5.3).

Compares Rust forward logits from `cargo run -p air-engine --example g2_check`
against frozen `tests/fixtures/*/ref_logits.json` within:
  max_abs_diff < 2e-2
  max_rel_diff < 5e-3

Also supports `--self-check` for pure-Python fixture & math verification.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ORACLE_DIR = Path(__file__).resolve().parent
if str(ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLE_DIR))

from make_fixtures import (  # noqa: E402
    ARCHS,
    FIXTURES_DIR,
    ROOT_DIR,
    _forward_mla,
    forward_pure,
    l2_normalize,
    load_safetensors,
    rms_norm,
    sigmoid,
    softplus,
    verify_fixtures,
)

MAX_ABS_DIFF = 2e-2
MAX_REL_DIFF = 5e-3
DEFAULT_RUST_CMD = "cargo run -p air-engine --example g2_check"


def compare_logits(actual: np.ndarray, ref: np.ndarray) -> tuple[float, float, bool]:
    """Compare actual vs reference logits against G2 thresholds."""
    a = np.asarray(actual, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    if a.shape != r.shape:
        if a.size == r.size:
            a = a.reshape(r.shape)
        else:
            raise ValueError(f"shape mismatch: actual={list(a.shape)} vs ref={list(r.shape)}")
    if not np.all(np.isfinite(a)):
        return float("inf"), float("inf"), False

    abs_diff = np.abs(a - r)
    max_abs = float(np.max(abs_diff))
    max_rel = float(max_abs / max(float(np.max(np.abs(r))), 1e-5))
    passed = (max_abs < MAX_ABS_DIFF) and (max_rel < MAX_REL_DIFF)
    return max_abs, max_rel, passed


def _verify_gdn_chunked_equivalence(
    x: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: dict[str, Any],
) -> float:
    """Verify GatedDeltaNet sequential delta rule matches chunked UT-transform (16.md §4.6)."""
    seq_len, _ = x.shape
    nkh = cfg["linear_num_key_heads"]
    nvh = cfg["linear_num_value_heads"]
    kd = cfg["linear_key_head_dim"]
    vd = cfg["linear_value_head_dim"]

    q = (x @ w[f"{prefix}.q_proj.weight"].T).reshape(seq_len, nkh, kd)
    k = (x @ w[f"{prefix}.k_proj.weight"].T).reshape(seq_len, nkh, kd)
    v = (x @ w[f"{prefix}.v_proj.weight"].T).reshape(seq_len, nvh, vd)
    if nvh != nkh:
        rep = nvh // nkh
        q = np.repeat(q, rep, axis=1)
        k = np.repeat(k, rep, axis=1)
    q = l2_normalize(q, axis=-1) / np.float32(math.sqrt(kd))
    k = l2_normalize(k, axis=-1)

    dt = softplus((x @ w[f"{prefix}.a_proj.weight"].T) + w[f"{prefix}.dt_bias"][None, :])
    alpha = np.exp(-softplus(w[f"{prefix}.A_log"])[None, :] * dt).astype(np.float32)
    beta = sigmoid(x @ w[f"{prefix}.b_proj.weight"].T)

    # Sequential recurrence
    state = np.zeros((nvh, kd, vd), dtype=np.float32)
    out_seq = np.zeros((seq_len, nvh, vd), dtype=np.float32)
    for t in range(seq_len):
        s_k = np.einsum("hkd,hk->hd", state, k[t])
        u_t = beta[t, :, None] * (v[t] - s_k)
        state = alpha[t, :, None, None] * state + np.einsum("hk,hd->hkd", k[t], u_t)
        out_seq[t] = np.einsum("hkd,hk->hd", state, q[t])

    # Chunked UT-transform with scalar decay (single chunk C = seq_len)
    out_chunk = np.zeros_like(out_seq)
    log_a = np.log(np.maximum(alpha, np.float32(1e-12)))
    cum_log_a = np.cumsum(log_a, axis=0)  # [T, nvh]
    for h in range(nvh):
        kh = k[:, h, :]
        vh = v[:, h, :]
        qh = q[:, h, :]
        bh = beta[:, h]
        # Decay matrix D[i, j] = exp(cum[i] - cum[j]) for i >= j, else 0
        diff = cum_log_a[:, h : h + 1] - cum_log_a[:, h : h + 1].T
        tril_mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))
        d_mat = np.where(tril_mask, np.exp(np.clip(diff, -60.0, 60.0)), 0.0).astype(np.float32)
        strict_tril = np.tril(np.ones((seq_len, seq_len), dtype=bool), k=-1)
        # In u_i = beta_i * (v_i - S_{i-1}^T k_i), S_{i-1} has decay D[i-1, j]
        cum_prev = np.concatenate([np.zeros((1,), dtype=np.float32), cum_log_a[:-1, h]])
        diff_prev = cum_prev[:, None] - cum_log_a[:, h][None, :]
        d_prev = np.where(strict_tril, np.exp(np.clip(diff_prev, -60.0, 60.0)), 0.0).astype(np.float32)
        # A[i, j] = I + tril(diag(beta) * (K K^T * D_{i-1, j}), -1)
        kk_decayed = (kh @ kh.T) * d_prev
        a_mat = np.eye(seq_len, dtype=np.float32) + bh[:, None] * kk_decayed
        t_mat = np.linalg.solve(a_mat, np.diag(bh))
        u_mat = t_mat @ vh
        qk_decayed = (qh @ kh.T) * d_mat
        out_chunk[:, h, :] = qk_decayed @ u_mat

    return float(np.max(np.abs(out_seq - out_chunk)))


def run_self_check(fixtures_dir: Path) -> int:
    """Verify fixture hashes, safetensors integrity, and mathematical invariants."""
    if verify_fixtures(fixtures_dir) != 0:
        return 1

    all_ok = True
    for name in ARCHS:
        arch_dir = fixtures_dir / name
        cfg = json.loads((arch_dir / "config.json").read_text(encoding="utf-8"))
        input_ids = np.asarray(json.loads((arch_dir / "input_ids.json").read_text(encoding="utf-8")), dtype=np.int64)
        weights = load_safetensors(arch_dir / "model.safetensors")
        ref_json = json.loads((arch_dir / "ref_logits.json").read_text(encoding="utf-8"))
        ref_logits = np.asarray(ref_json["logits"], dtype=np.float32)

        pred_logits, _ = forward_pure(name, cfg, weights, input_ids)
        max_abs, max_rel, ok = compare_logits(pred_logits, ref_logits)

        extra_notes: list[str] = []
        if name == "deepseek_v2":
            x0 = rms_norm(
                weights["model.embed_tokens.weight"][input_ids[0]],
                weights["model.layers.0.input_layernorm.weight"],
                cfg["rms_norm_eps"],
            )
            mla_abs = _forward_mla(x0, weights, "model.layers.0.self_attn", cfg, absorbed=True)
            mla_unabs = _forward_mla(x0, weights, "model.layers.0.self_attn", cfg, absorbed=False)
            mla_diff = float(np.max(np.abs(mla_abs - mla_unabs)))
            extra_notes.append(f"mla_abs_vs_unabs={mla_diff:.2e}")
            if mla_diff >= 1e-5:
                ok = False

        if name == "qwen3_next":
            x0 = rms_norm(
                weights["model.embed_tokens.weight"][input_ids[0]],
                weights["model.layers.0.input_layernorm.weight"],
                cfg["rms_norm_eps"],
                zero_centered=True,
            )
            gdn_diff = _verify_gdn_chunked_equivalence(x0, weights, "model.layers.0.linear_attn", cfg)
            extra_notes.append(f"gdn_seq_vs_chunk={gdn_diff:.2e}")
            if gdn_diff >= 1e-4:
                ok = False

        if name == "gemma2":
            if "lm_head.weight" in weights:
                ok = False
                extra_notes.append("lm_head_not_tied")
            max_cap = float(np.max(np.abs(ref_logits)))
            extra_notes.append(f"max_softcap={max_cap:.3f}")
            if max_cap > cfg["final_logit_softcapping"] + 1e-6:
                ok = False

        if name == "bert":
            emb_json = json.loads((arch_dir / "ref_embedding.json").read_text(encoding="utf-8"))
            mean_norm = float(np.linalg.norm(np.asarray(emb_json["mean_embedding"], dtype=np.float32)))
            cls_norm = float(np.linalg.norm(np.asarray(emb_json["cls_embedding"], dtype=np.float32)))
            extra_notes.append(f"emb_norms=({mean_norm:.6f},{cls_norm:.6f})")
            if abs(mean_norm - 1.0) > 1e-5 or abs(cls_norm - 1.0) > 1e-5:
                ok = False

        status = "PASS" if ok else "FAIL"
        notes_str = f" ({', '.join(extra_notes)})" if extra_notes else ""
        print(f"[{status}] {name:12s} max_abs={max_abs:.2e} max_rel={max_rel:.2e}{notes_str}")
        if not ok:
            all_ok = False

    if not all_ok:
        print("G2 SELF-CHECK FAILED", file=sys.stderr)
        return 1
    print("G2 ALL 7 ARCHS PASSED")
    return 0


def _load_rust_outputs(output_dir: Path, stdout_text: str) -> dict[str, np.ndarray]:
    """Collect Rust-computed logits from output_dir files or stdout JSON lines."""
    found: dict[str, np.ndarray] = {}

    for arch in ARCHS:
        bin_p = output_dir / f"{arch}_logits.bin"
        json_p = output_dir / f"{arch}_logits.json"
        alt_json_p = output_dir / f"{arch}.json"
        if bin_p.is_file():
            found[arch] = np.frombuffer(bin_p.read_bytes(), dtype="<f4")
        elif json_p.is_file():
            payload = json.loads(json_p.read_text(encoding="utf-8"))
            data = payload["logits"] if isinstance(payload, dict) else payload
            found[arch] = np.asarray(data, dtype=np.float32)
        elif alt_json_p.is_file():
            payload = json.loads(alt_json_p.read_text(encoding="utf-8"))
            data = payload["logits"] if isinstance(payload, dict) else payload
            found[arch] = np.asarray(data, dtype=np.float32)

    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        arch = obj.get("arch")
        if arch in ARCHS and "logits" in obj and arch not in found:
            found[arch] = np.asarray(obj["logits"], dtype=np.float32)

    return found


def run_rust_verify(fixtures_dir: Path, rust_cmd: str, logits_dir: Path | None) -> int:
    """Verify fixture integrity, run Rust g2_check (or read logits_dir), compare all 7 archs."""
    if verify_fixtures(fixtures_dir) != 0:
        return 1

    stdout_text = ""
    with tempfile.TemporaryDirectory(prefix="air_g2_") as tmp:
        out_dir = logits_dir if logits_dir is not None else Path(tmp)
        if logits_dir is None:
            cmd = shlex.split(rust_cmd) + ["--", "--fixtures-dir", str(fixtures_dir), "--output-dir", str(out_dir)]
            proc = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True)
            stdout_text = proc.stdout
            if proc.returncode != 0:
                if proc.stdout:
                    print(proc.stdout, file=sys.stderr)
                if proc.stderr:
                    print(proc.stderr, file=sys.stderr)
                print(f"FAIL: Rust runner exited with code {proc.returncode}: {' '.join(cmd)}", file=sys.stderr)
                return proc.returncode

        rust_logits = _load_rust_outputs(out_dir, stdout_text)

    all_ok = True
    for name in ARCHS:
        ref_json = json.loads((fixtures_dir / name / "ref_logits.json").read_text(encoding="utf-8"))
        ref_arr = np.asarray(ref_json["logits"], dtype=np.float32)
        if name not in rust_logits:
            print(f"[FAIL] {name:12s} missing Rust output logits", file=sys.stderr)
            all_ok = False
            continue
        max_abs, max_rel, ok = compare_logits(rust_logits[name], ref_arr)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name:12s} max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
        if not ok:
            all_ok = False

    if not all_ok:
        print("G2 VERIFICATION FAILED", file=sys.stderr)
        return 1
    print("G2 ALL 7 ARCHS PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Air.rs Rust logits against G2 golden fixtures.")
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES_DIR, help="Golden fixtures directory.")
    parser.add_argument("--self-check", action="store_true", help="Run pure-Python self-verification on fixtures.")
    parser.add_argument("--rust-cmd", type=str, default=DEFAULT_RUST_CMD, help="Rust verification command.")
    parser.add_argument("--logits-dir", type=Path, default=None, help="Optional pre-generated Rust logits dir.")
    args = parser.parse_args()

    if args.self_check:
        return run_self_check(args.fixtures_dir)
    return run_rust_verify(args.fixtures_dir, args.rust_cmd, args.logits_dir)


if __name__ == "__main__":
    raise SystemExit(main())
