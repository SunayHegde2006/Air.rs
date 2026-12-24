<p align="center">
  <img src="assets/banner-github.png" alt="Air.rs Banner" width="100%">
</p>

<p align="center">
  <strong>Zero-config, hardware-native LLM and embedding inference engine written in Rust</strong>
</p>

<p align="center">
  <a href="https://github.com/SunayHegde2006/Air.rs"><img src="https://img.shields.io/badge/version-2.1.0-E74D07" alt="version"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-4ADE80" alt="license"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B%20%7C%20nightly-F57C20" alt="rust">
  <img src="https://img.shields.io/badge/TUI-ratatui%2010--view-E74D07" alt="tui">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-A0A4B0" alt="platform">
</p>

```bash
# 2-second prebuilt install (Linux / macOS / WSL)
curl -fsSL https://raw.githubusercontent.com/SunayHegde2006/Air.rs/main/install.sh | sh
# Or via cargo-binstall (prebuilt binary) / source / Python wheel
cargo binstall air-cli   # or: cargo install air-cli   |   pip install air-rs
# Windows (PowerShell): irm https://raw.githubusercontent.com/SunayHegde2006/Air.rs/main/install.ps1 | iex
```

<p align="center">
  <img src="assets/tui_demo.gif" alt="Air.rs v2.1.0 Interactive 10-View TUI VHS demo (opening in Flame Orange #E74D07, loading a model, streaming, toggling /serve)" width="100%">
</p>
<p align="center">
  <sub>Recorded with <a href="https://github.com/charmbracelet/vhs">VHS</a> from the real <code>air-rs v2.1.0</code> release binary (reproduce via <code>vhs assets/demo.tape</code>). Uses the 64-dim <code>tests/fixtures/llama</code> golden fixture (no tokenizer bundled, hence raw <code>token_*</code> output).</sub>
</p>

> **Honesty first — G1 Physics Gate (real RTX 3060 measurements, no hype charts):** We publish our rejected kernels alongside the verified ones. `gemm_f1_q4_prefill_v2` was **rejected** after executing only **50.0% (2,097,152 / 4,194,304)** of required MMA instructions (columns `[bn+64..bn+128)` left zeroed); `gemm_f1_q4_prefill_v3` executes **100%** of required MMA (`max_diff = 0.000893`, `15886.01 µs`, `1.081 TFLOPS` on `M=512, N=4096, K=4096`).

<p align="center">
  <img src="assets/bench_prefill_audit.svg" alt="G1 Physics Audit: prefill_v2 rejected at 50% MMA vs prefill_v3 verified at 100%" width="100%">
</p>

<p align="center">
  <img src="assets/bench_cpu_simd.svg" alt="Air.rs CPU SIMD Optimization" width="100%">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Interactive TUI (v2.1.0)](#interactive-tui-v210)
- [Installation & Uninstallation](#installation--uninstallation)
- [Architecture](#architecture)
- [Workspace Crates](#workspace-crates)
- [Model Primitives (`ArchSpec`)](#model-primitives-archspec)
- [Quantization Support (UQE)](#quantization-support-uqe)
- [Infinite Context Engine (ICE)](#infinite-context-engine-ice)
- [Hardware Backends & Zero-Toolkit PTX](#hardware-backends--zero-toolkit-ptx)
- [Speculative Decoding](#speculative-decoding)
- [Verification & Oracle Stack (G1–G7)](#verification--oracle-stack-g1g7)
- [Measured Hardware Profile](#measured-hardware-profile-ryzen-5-7600--rtx-3060)
- [Next-Gen Inference Research Modules (v2.1.0)](#next-gen-inference-research-modules-v210)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [HTTP / HTTPS Server & Embeddings](#http--https-server--embeddings)
- [Python Bindings & Integrations](#python-bindings--integrations)
- [C / C++ Integration](#c--c-integration)
- [Building from Source](#building-from-source)
- [Migration from v1.3.0](#migration-from-v130)
- [License](#license)
- [AI Use Disclaimer](#ai-use-disclaimer)

---

## Overview

Air.rs v2.1.0 is a modular, 11-crate Rust workspace + Python SDK + 5 ecosystem integrations for quantized LLM generation, hybrid linear-attention inference, and local embeddings. It separates model topology (`ArchSpec` primitives) from quantization math (6 UQE kernel families), context hierarchy (hybrid-aware `PagedKvCache` + `RadixCacheTree` + KIVI + NVMe spill), and hardware dispatch (`CUDA`, `ROCm`, `Metal`, `wgpu`, `CPU AVX-512F/AVX2/NEON`).

**Key properties:**
- **Unified 10-view Terminal UI (`ratatui`):** Run `air-rs` on any interactive TTY to launch the branded Obsidian/Flame Orange (`#181820` / `#E74D07`) TUI with Chat, Models, Quantize (67-format F1–F6), Serve, Bench, **Connect** (16 harnesses), **Tune**, **Drafters** (9 strategies), **Download** (zero-config HF Hub with `HF_TOKEN` auth, `429` retry, `Range` resume & unknown-arch compat badges), and **Place** (interactive GPU VRAM / CPU SIMD / System RAM / NVMe SSD overrides with hardware-recommended defaults)
- **Runtime-dispatched CPU SIMD (`dot_f32_fast`):** `AVX-512F` (16-wide FMA) → `AVX2+FMA` (8-wide) → `NEON` (4-wide) → unrolled scalar, with `std::thread::scope` row parallelism tuned at `>= 8M` MACs (verified **4.08×** speedup on `tests/fixtures/llama`, zero thread-spawn regression on small shapes)
- **Primitive-based `ArchSpec` composition:** 60+ `model_type` presets/aliases across Llama 3/4, Gemma 2/3/3n/4, Qwen 2.5/3/3.5/3.8/VL/Omni, PrismML Bonsai 2/2.5, Inkling 2 Mini, GPT-OSS, DeepSeek-V2/V3/V3.2, GLM-4.5/5, Kimi K2, LFM2, Nemotron-H, Granite MoE Hybrid, Falcon-H1, MiniMax M1/M2, RWKV-6/7, Mistral 3, Cohere Command-A, EXAONE 4, SmolLM3, ERNIE 4.5 MoE, Hunyuan-V1, Seed-OSS, OLMo 2/3, Phi-3/4, Mamba-2, ModernBERT, and BERT
- **Hybrid-aware memory allocation:** `PagedKvCache::blocks_for_layer` allocates `0` KV blocks for recurrent layers (`GatedDeltaNet`, `Mamba2`, `LightningAttn`, `ShortConv`)
- **Zero-toolkit GPU wheels:** embeds `compute_80` PTX (`kernels/ptx/compute_80.ptx`) loaded via `cuModuleLoadDataEx` using only the NVIDIA driver (`libcuda.so.1`) — no CUDA toolkit required at runtime
- **External oracle gates (G1–G7):** physics floor & work-accounting (`air-bench`), sha256-manifested SafeTensors golden logits (`g2_verify.py`), perplexity (`g3_perplexity.sh`), regression gating & auto-bisect (`perf_gate.py`, `perf_bisect.sh`), and 10,000-case ASAN safety fuzzing (`fuzz_safety`)
- **Full model ergonomics:** SafeTensors (single & sharded, incl. `FP8_E4M3`/`FP8_E5M2` + paired scales) & GGUF loaders (with canonical upstream + PrismML IDs and 30+ arch aliases), HF `tokenizer.json` + BPE/SentencePiece/Tiktoken/WordPiece (`<0xXX>` byte-fallback decode), 11-family `ChatTemplateFormatter` (`ChatML`, `Llama3`, `Llama4`, `Gemma`, `Gemma4`, `DeepSeek`, `Glm`, `Kimi`, `Harmony`, `Mistral`, `Auto`), `MultiLoraPool`, TLS/HTTPS (`rustls` + `tokio-rustls`), `/v1/embeddings`, and `air_rs.embed()`

---

## Interactive TUI (v2.1.0)

Running `air-rs` with no arguments on an interactive TTY opens the unified 10-view TUI automatically (pass `--no-tui` or any subcommand for scriptable CLI usage):

| View | Key | Capabilities |
|---|---|---|
| **Chat & Run** | `1` | Multi-turn token streaming, `Ctrl+S` cancel, `Ctrl+E` edit last, `Ctrl+J` newline, `Ctrl+A` image/audio/video attach, JSON Schema FSM modal, slash commands (`/temp`, `/spec`, `/system`, `/save`, `/copy`), OSC 52 clipboard |
| **Models & Pull** | `2` | Auto-scans `~/.air-rs/hub`, `~/.cache/huggingface/hub`, `~/.lmstudio/models`, `./models`, `./tests/fixtures` (+ custom dirs), VRAM fit badges (`✓ Fits`, `! Tight`, `× Offload`), HF pull with progress & cancel, one-key hand-off (`Enter` Chat, `q` Quantize, `s` Serve, `e` Eval) |
| **Quantize Studio** | `3` | Live before/after size & VRAM projection across all 67 F1–F6 formats (incl. `Q4_0`, `Q8_0`, `Q1_0_g128` `1.125 bpw`, `PTQ1_0` `1.750 bpw`, `IQ*`, `FP8`, `NVFP4`, `MXFP4/6/8`, `GPTQ`, `AWQ`, `EXL2`, `HQQ`), per-tensor progress, cancel support |
| **Server Control** | `4` | Embedded HTTP/HTTPS lifecycle with graceful shutdown, live `curl` / OpenAI Python / LangChain / LlamaIndex snippet tabs, masked API keys, timestamped request log tail |
| **System, Bench & Eval** | `5` | Live GPU/CPU hardware profile, throughput benchmark with `Δ%` vs previous run, perplexity sparkline, embedding cosine playground (`Ctrl+L` pool, `Ctrl+N` norm) |
| **Connect** | `6` | 16 AI coding harnesses (`OpenCode`, `Codex CLI`, `Claude Code`, `Cline`, `oh-my-pi`/`omp`, `pi`/`pi.dev`, `Hermes Agent`, `OpenClaw`, `DeepSeek Harness`, `Aider`, `Continue.dev`, `Roo Code`, `Kilo Code`, `Goose`, `Zed`, `OpenHands`): config preview, `c` copy, `w` write with `.bak` backup, `k` toggle key, `h` live HTTP/1.1 endpoint probe |
| **Tune** | `7` | Strata-style 6-candidate sweep (`Baseline γ=0`, `N-gram γ=2`, `N-gram γ=4`, `EAGLE-2 γ=4`, `EAGLE-3 γ=4`, `DFlash γ=4`) with live gauge & ETA, safe `s` stop (writes nothing until all 6 finish), atomic save to `~/.air-rs/tuning.json`, `[a]` apply winner |
| **Drafters** | `8` | Swap live across all 9 native speculative strategies (`N-gram`, `Lookahead`, `MTP`, `DFlash 2`, `DFlash`, `EAGLE-3`, `EAGLE-2`, `DSpark`, `Medusa`), attach/clear local checkpoints (`l`/`x`), and pull & auto-attach curated HuggingFace drafters (`incoai/*`, `z-lab/*`, `RedHatAI/*`, `thoughtworks/*`, `nvidia/*`, `LiquidAI/*`) |
| **Download** | `9` | Zero-config HuggingFace GGUF downloader: search (`/`), **`t` save `HF_TOKEN`** (`0600` `~/.air-rs/hf_token`, auto-reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `~/.cache/huggingface/token`), `429`/`503` `Retry-After` backoff, **`Range` resumable `.download.tmp`**, live **Compat badge** (`Native` / `GenericFallback` / `Unsupported`), pick Model → Provider → Quant (`←/→`) with VRAM Fit, toggle Vision `mmproj` (`v`) & MTP (`m`) |
| **Place** | `0` | Interactive per-component hardware override (`GPU VRAM` ↔ `CPU SIMD` ↔ `System RAM` ↔ `NVMe SSD`) showing each component's hardware-recommended default (`★ rec` vs `✎ custom`), live VRAM budget gauge with over-budget warning, real activation PCIe/tok readout, `r` reset to recommended, `s` save to `~/.air-rs/placement.json` |

Press `Ctrl+P` anywhere for the fuzzy **Command Palette**, `?` / `F1` for keyboard reference, and set `NO_COLOR=1` for monochrome terminals. Palette matches `assets/banner-github.png`: Obsidian `#181820`, Surface `#282830`, Flame `#E74D07`, Ember `#F57C20`.

---

## Installation & Uninstallation

**Linux, macOS, BSD, WSL (Bash / Zsh / Fish):**
```bash
curl -fsSL https://raw.githubusercontent.com/SunayHegde2006/Air.rs/main/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/SunayHegde2006/Air.rs/main/install.ps1 | iex
```

**Cargo (`cargo-binstall` / source):**
```bash
cargo binstall air-cli   # or: cargo install air-cli
```

**Uninstallation:**
```bash
curl -fsSL https://raw.githubusercontent.com/SunayHegde2006/Air.rs/main/uninstall.sh | sh
# Keep downloaded models in ~/.air-rs:
curl -fsSL https://raw.githubusercontent.com/SunayHegde2006/Air.rs/main/uninstall.sh | sh -s -- --keep-data
```

*Custom install directory: `AIR_INSTALL_DIR`; pinned release tag: `AIR_VERSION` (e.g. `2.1.0`). Windows supports `uninstall.ps1` with optional `--keep-data`.*

---

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Air.rs v2.1.0 Workspace Architecture" width="100%">
</p>

### Architecture-Aware Heterogeneous Tiered Placement (`air-rs plan`)

Air.rs decomposes every supported `ArchSpec` model and maps each component to the exact hardware tier matched to its physics (`crates/air-engine/src/placement.rs`), extending Strata / KTransformers / DeepSeek Engram with **per-layer hybrid 0-KV**, **per-head DuoAttention**, and **4.5 bpw TurboQuant + MLA latent KV compression**:

| Component | Target Hardware Tier | Why |
|---|---|---|
| Attention, mixers, routers, shared experts, MTP head | **GPU VRAM** | Hit on 100% of tokens; compute-bound |
| Hot routed MoE experts (Zipf-ranked) | **GPU VRAM** | Reclaimed VRAM from 0-KV recurrent/shared layers caches more hot experts |
| Cold routed MoE experts | **CPU SIMD (System RAM)** | Computed in-place via AVX-512F/AVX2/NEON (**`0.0 MB/tok` PCIe streaming**) |
| Active reading KV (Retrieval heads) | **GPU VRAM** | Compressed 4.5 bpw TurboQuant + MLA latent (0 blocks on recurrent/shared tail) |
| Warm / historical KV pages | **System RAM** | Paged compressed overflow outside active window |
| Vision tower (`mmproj-BF16.gguf` / `Q8_0`) | **CPU SIMD** *(or VRAM if spare)* | Runs once per image; frees 490–903 MiB VRAM for hot experts & active KV |
| N-gram / Engram & Gemma 4 PLE lookup tables | **NVMe SSD / mmap RAM** | Deterministic token-ID addressing; zero VRAM cost |

<p align="center">
  <img src="assets/bench_tiered_placement.svg" alt="Air.rs Heterogeneous Tiered Placement Proof" width="100%">
</p>

**Measured vs Analytical/Simulated Disclosure (`cargo run --release -p air-engine --example placement_proof`):**
- **MEASURED live on Ryzen 5 7600 (AVX-512F) + RTX 3060 12GB:**
  - `2.65 MiB` Q4 expert PCIe H2D transfer alone (`cuda_memcpy_htod`): **`0.296 ms`** (`8.35 GB/s`)
  - Real `4 KiB` `f16` hidden-state bidirectional round-trip (`D2H + H2D`): **`0.047 ms`**
  - CPU SIMD in-place matvec (`dot_f32_fast`, 1 projection `[2048, 768]`): **`0.074 ms`** *(3-proj SwiGLU + round-trip estimate: **`0.270 ms`**, still below the `0.296 ms` weight-copy floor alone)*
- **ANALYTICAL / SIMULATED (NOT live 35B/671B checkpoint runs; modeled from arch dims + Zipf skew=1.1):**
  - `Qwen4-35B-A3B` (`10 KV / 30 0-KV`): Naive FP16 `2.68 GB` → Strata INT8 `0.04 GB` → **Air.rs `0.02 GB`** | PCIe/tok: Naive weights `49.1 MB` → **real `f16` activations `0.17 MB`**
  - `Gemma-4-26B-A4B` (`24 KV / 6 0-KV`): Naive FP16 `4.03 GB` → Strata INT8 `0.20 GB` → **Air.rs `0.11 GB`** | PCIe/tok: Naive weights `24.3 MB` → **real `f16` activations `0.07 MB`**
  - `Bonsai-2.5-27B` (`16 KV / 48 0-KV`, `1.75 bpw`): Naive FP16 `4.29 GB` → Strata INT8 `0.07 GB` → **Air.rs `0.04 GB`** | fits 100% VRAM → `0.00 MB/tok`
  - `DeepSeek-V3-671B` (`61 MLA`): Naive FP16 `131.00 GB` → Strata INT8 `8.19 GB` → **Air.rs `0.08 GB`** *(MLA latent + 4.5 bpw + DuoAttn)* | PCIe/tok: Naive weights `11,529 MB` → **real `f16` activations `1.67 MB`**
  - `Llama-3.1-8B` (`32 KV`): Naive FP16 `4.29 GB` → Strata INT8 `0.27 GB` → **Air.rs `0.15 GB`** | fits 100% VRAM → `0.00 MB/tok`

### Contributing Real Hardware Benchmarks (Help Replace Simulated Rows!)

The 35B/27B/26B/671B rows above are **analytical simulations**, and `tests/fixtures/*` are 64-dim golden verification fixtures. If you have a real downloaded checkpoint and want to replace simulated rows with **verified real-world measurements**, please open a PR with your hardware specs and output from:

```bash
./target/release/air-rs system
./target/release/air-bench --peak-check --json kernel_profile.json
cargo run --release -p air-engine --example placement_proof > placement_proof.json
./target/release/air-rs tune --model /path/to/your-model.gguf --tokens 32
./target/release/air-rs perplexity /path/to/your-model.gguf --file /path/to/wikitext-2.txt --context 512 --chunks 40
```

### Handling New / Future Models, Quantizations & HF Rate Limits

- **Future / unknown architectures:** `assess_hf_compatibility` checks repo & file names inside `[9] Download` and tags every repo as **Native** (preset match), **Generic ArchSpec Fallback** (auto-composes `Sdpa`/`RmsNorm`/`SwiGlu`/`Rope` from `config.json` with a warning to verify via `perplexity`), or **Unsupported** (explicitly flags unrecognized quant tokens rather than crashing or corrupting output).
- **Authenticated HuggingFace downloads:** Air.rs reads tokens automatically from `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `~/.cache/huggingface/token` (`huggingface-cli login`), or `~/.air-rs/hf_token` (saved via **`t`** in `[9] Download` with `0600` permissions on Unix). Requests retry `429`/`503` using `Retry-After` + exponential backoff and preserve `.download.tmp` for **HTTP `Range` resumable downloads** — no wasted bandwidth on multi-GB files.

### Attention Kernel Dispatch (`crates/air-hal/src/dispatch.rs`)

| Phase | Hardware | Kernel Selected | Runtime Execution Status |
|---|---|---|---|
| Prefill | CUDA `sm >= 90` | `FlashAttention3` | Enum dispatch routes to `fa3` (CPU FA2 fallback until `sm_90` TMA/`wgmma` added) |
| Prefill | CUDA `sm >= 75` | `FlashAttention2` | CUDA (`flash_attn.cu`) + CPU tiled `fa2.rs` |
| Decode | CUDA `sm >= 75` | `FlashDecodingPlusPlus` | CUDA (`flash_attn.cu` / `swa_attention.cu`) + CPU split-K (`SPLIT_K=56`) |
| Prefill / Decode | ROCm | `FlashAttention2` / `FlashDecoding` | `libamdhip64.so` FFI probe only (no HIP kernels compiled) |
| Prefill / Decode | Apple Metal | `MetalTiledAttention` / `MetalPagedAttention` | Metal source in `kernels/src/metal/air_kernels.metal`; macOS `.metallib` built in CI |
| Any | WebGPU | `WgpuAttention` | Real `wgpu` storage-buffer compute dispatch + WGSL shaders |
| Any | CPU | `CpuTiledAttention` | Tiled SIMD (`AVX2+FMA` / `AVX-512F` / `NEON` / tiled fallback) |

---

## Workspace Crates

| Crate | Type | Responsibility |
|---|---|---|
| `air-core` | `lib` | `ArchSpec` primitives (`LoopSchedule`, `text_config` unwrap, explicit hybrid patterns), GGUF + SafeTensors (`FP8` + paired scale) loaders, zero-copy `mmap` `PackedWeightStore`, HF `tokenizer.json` / BPE / SentencePiece / Tiktoken / WordPiece, `ChatTemplateFormatter`, Walsh-Hadamard transform, `ExpertRouter`, `ArchForwardEngine` (`forward_logits`, `forward_next_token_cached`, `SessionCache`, `embed`) |
| `air-hal` | `lib` | Real CUDA Runtime/Driver FFI (`cudaMalloc`, streams, events, `CudaDecodeGraph`, L2 persistence, `cuModuleLoadDataEx` PTX JIT), ROCm, Metal, `wgpu` storage-buffer dispatch, AVX2/AVX-512/NEON CPU GEMM, Split-K FlashDecoding++ |
| `air-uqe` | `lib` | Six quantization families (F1 `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q2_K`–`Q8_K`, F2 `IQ1_S`–`IQ4_XS`/`IQ4_NL`, F3 `FP8`/`NVFP4`/`MXFP4`/`MXFP6`/`MXFP8`, F4 `INT8`/`AWQ`/`GPTQ`, F5 `Q1_0_g128`/`PTQ1_0`/`PQ2_0`/`BitNet`/`Ternary`/`NF4`, F6 Sparse) |
| `air-ice` | `lib` | Layer-aware `PagedKvCache` (`blocks_for_layer`), multi-tenant `RadixCacheTree` (insert, split, pin, LRU/LFU eviction), KIVI 4-bit KV compress/decompress, Attention Sinks, `ResourceGovernor`, NVMe spill |
| `air-mie` | `lib` | CLIP RGB patch extraction, keyframe video processing, Hann-windowed radix-2 FFT + triangular Mel spectrogram audio (`audio.rs`), 512-token chunked prefill |
| `air-engine` | `lib` | `ExecutionEngine` (`open_gguf_packed`, `SessionCache`), `DecodeExecutor` (`quantized_matvec_gpu` / `run_gpu_q4_gemv`), `MultiLoraPool`, `Sampler` (repetition penalty, temperature, `min_p`, `top_k`, `top_p`), `FsmGrammarEngine` (JSON Schema / Regex / Choice), 8 speculative drafters + `TreeAttention` verification, `embed()`, `eval_perplexity()` |
| `air-server` | `lib` | Axum REST server with shared `AppState`, HTTP + TLS/HTTPS (`rustls` + `tokio-rustls`), `POST /v1/chat/completions` (streaming SSE & non-streaming), `POST /v1/responses` (Codex CLI), `POST /v1/messages` (Claude Code / Anthropic adapter), `POST /v1/embeddings`, `GET /v1/models`, `GET /health`, Bearer API key auth & RPM rate limiting |
| `air-cli` | `bin: air-rs` | 10-view `ratatui` TUI (default on TTY; `--no-tui` for headless) + CLI (`run`, `embed`, `perplexity`, `serve`, `bench`, `system`, `pull`, `quantize`, `tune`, `plan`) |
| `air-ffi` | `cdylib + staticlib` | C ABI (`air.h`: `air_engine_init`, `air_engine_free`, `air_engine_generate`, `air_engine_embed`, `air_server_start`) |
| `air-python` | `cdylib` | PyO3 ABI3 extension `air_rs` (`Engine`, `embed`, `start_server`, non-blocking 24h cached `check_async`) |
| `air-bench` | `bin: air-bench` | Hardware microbenchmark calibration (`--calibrate-peaks`), CUDA-event `time_kernel`, NCU CSV ingestion, `verify_work_done`, and G1 physics gate (`--peak-check`, `--verify-v2-fails`) |

---

## Model Primitives (`ArchSpec`)

`crates/air-core/src/arch/primitives.rs` models transformer and hybrid state-space architectures orthogonally:

- **Mixers:** `Sdpa`, `Mla`, `SlidingWindow`, `LearnedSparse`, `GatedDeltaNet`, `LightningAttn`, `Mamba2`, `Rwkv`, `ShortConv`
- **KV Sharing:** `Full`, `Grouped(usize)`, `Single`, `Latent(usize)`
- **Position:** `None`, `Rope`, `RopePartial`, `Yarn`, `LongRope`, `NtkDynamic`, `Alibi`, `MRope`
- **Normalization & Placement:** `RmsNorm`, `LayerNorm`, `RmsNormZeroCentered` `(1 + w)` with `Pre`, `Post`, `Sandwich`
- **FFN & Routing:** `SwiGlu`, `GeGlu`, `Gelu`, `Relu2`, `MoeTopK`, `MoeShared`, `MoeLatent` (`Softmax`, `SigmoidBias`, `GroupLimitedGreedy`)
- **Gates, Logits & Flags:** `OutputGate`, `QkGate`, `Softcap { attn, final_ }`, `TIED_EMBEDDINGS`, `QK_NORM`, `MTP_HEADS`, `ATTN_RESIDUAL`, `BIDIRECTIONAL`

Verified against sha256-manifested SafeTensors golden fixtures (`tests/fixtures/`) for all 7 baseline architectures (`llama`, `gemma2`, `gemma3`, `qwen3_next`, `deepseek_v2`, `mamba2`, `bert`) and 7 latest 2025/2026 architectures (`bonsai25`, `inkling2`, `gemma4`, `llama4`, `gpt_oss`, `glm5`, `lfm2`).

### Supported 2025/2026 Models & Architectures

| Model Family | HF `model_type` / Config Keys | Key Primitives & Capabilities |
|---|---|---|
| **PrismML Bonsai 2 / 2.5** (27B, 8B, 4B, 2B) | `prism_hadamard_qwen35`, `bonsai`, `qwen3_8` | `Q1_0_g128`, `PTQ1_0`, `PQ2_0` sub-bit codecs, blockwise Walsh-Hadamard transform (`hadamard.json`), `GatedDeltaNet`, `MTP` heads (`num_nextn_predict_layers`) |
| **Thinking Machines Inkling 2 Mini** | `inkling2_loop`, `inkling2` | Looped core layers (`LoopSchedule`), `gate_rank` cross-pass gating, `k_sconv` / `v_sconv` short conv, `NVFP4`, `MXFP8`, `local_layer_ids`, `DSpark` speculative drafting |
| **Qwen 3.8 / 3.5 / 3-MoE / VLM** | `qwen3_8`, `qwen3_5`, `qwen3_5_moe`, `qwen3_vl`, `qwen2_5_vl` | Nested `text_config` unwrapping, `GatedDeltaNet` + `OutputGate` + `RmsNormZeroCentered`, real 3D `MRope`, `MoeTopK` / `MoeShared` |
| **Google Gemma 4** | `gemma4`, `gemma4_text` | Per-Layer Embeddings (`PLE` / `hidden_size_per_layer_input`), `num_kv_shared_layers`, `attention_k_eq_v`, `global_head_dim`, `p-RoPE`, 26B-A4B MoE |
| **Meta Llama 4** | `llama4`, `llama4_text` | `attention_chunk_size`, iRoPE (`no_rope_layers`), `attn_temperature_tuning`, interleaved MoE (`interleave_moe_layer_step`) |
| **OpenAI GPT-OSS** | `gpt_oss` | Learned attention `sinks`, `swiglu_limit`, alternating SWA/full attention + `MXFP4`, Harmony chat template |
| **Z.ai GLM-5 / 4.5, DeepSeek-V3.2, Moonshot Kimi K2** | `glm_moe_dsa`, `glm4_moe`, `deepseek_v32`, `kimi_k2` | Real `LearnedSparse` (DSA) indexer + `Mla` latent KV, `first_k_dense_replace`, `GroupLimitedGreedy` / `SigmoidBias` routing, `MTP_HEADS` |
| **Hybrid / Dense 2025–2026 Families** | `lfm2`, `lfm2_moe`, `lfm2_vl`, `nemotron_h`, `granite_moe_hybrid`, `minimax_m2`, `mistral3`, `cohere2`, `exaone4`, `smollm3`, `ernie4_5_moe`, `hunyuan_v1`, `seed_oss`, `olmo3`, `phi4` | **Liquid AI LFM2 / LFM2-MoE** (`ShortConv`), **NVIDIA Nemotron-H** & **IBM Granite MoE Hybrid** (`Mamba2` + `Relu2`/`SwiGlu` + `hybrid_override_pattern`), **MiniMax M2** (`LightningAttn`), **Mistral 3 / Ministral 3**, **Cohere Command-A** (`cohere2`), **EXAONE 4**, **SmolLM3**, **ERNIE 4.5 MoE**, **Hunyuan-V1**, **Seed-OSS**, **OLMo 3**, **Phi-4** |

- **Newly added v2.1.0 presets & GGUF aliases:** `falcon_h1`, `gemma3n`, `glm5`, `minimax_m1`, `rwkv6`/`rwkv7`, `modernbert`, `qwen3_omni` (text tower), plus 25+ GGUF architecture aliases in `pipeline.rs` (`deepseek3`, `glm4`, `glm4moe`, `glm5`, `kimi-k2`, `gpt-oss`, `falcon-h1`, `granitehybrid`, `minimax-m1`/`m2`, `gemma3n`/`gemma4`, `rwkv6`/`7`, `qwen2vl`/`3vl`, `command-r`, `phi3`/`4`, `olmo2`/`3`, `mistral3`/`devstral`/`magistral`, `nomic-bert`/`modern-bert`, `mamba`/`mamba2`).
- **3D MoE load memory fix:** `ExecutionEngine::from_gguf` no longer retains the redundant unsplit 3D MoE tensor alongside split per-expert tensors, nearly halving MoE host RAM on load.

> **Execution note (honest current state):** `ExecutionEngine::from_gguf_packed` keeps **all 2D linear matrices, 3D fused MoE expert slices, embeddings, and `lm_head` zero-copy in `mmap`** (`PackedWeightStore`, verified **`244.2×`** smaller eager `f32` `WeightStore` on a 2-layer `Q4_0` GGUF, `max_err = 4.77e-7` vs eager), loading only tiny 1D norms/biases/conv kernels into `f32`. Both prefill (`rows > 1`, batched Tensor Core MMA **`launch_gemm_f1_q4_prefill_v3`**) and decode (`rows = 1`, **`15/15`** transformer layers + `lm_head`) dispatch through `TieredLinearBackend` obeying `~/.air-rs/placement.json` live: `GpuVram` executes real CUDA kernels on RTX 3060, while `CpuSimd`/`SystemRam` executes zero-copy `mmap` `PackedWeightStore::matvec_f32_with` (all 6 quant families via per-tensor callback) or runtime-dispatched AVX-512F/AVX2/NEON `dot_f32_fast`. `SessionCache` persists **all 9 mixer families (`Sdpa`, `SlidingWindow`, `GatedDeltaNet`, `Mamba2`, `ShortConv`, compressed latent `Mla`, `Rwkv`, `LearnedSparse`, and `LightningAttn`) plus `loop_schedule` (multi-pass looped blocks), `k_sconv`/`v_sconv`, `PLE`, and `Flags::ATTN_RESIDUAL` (DAR)** across tokens (`< 1e-4` parity on `qwen3_next`, `mamba2`, `lfm2`, `deepseek_v2`, `rwkv`, `glm5`, `inkling2`, and `LightningAttn+DAR`). `air-server`, `air-cli`, `air-ffi`, and `air-python` all load SafeTensors, zero-copy `mmap` `.gguf` (incl. 3D fused MoE experts), and `.uqe.json` manifests via shared `ExecutionEngine`. Remaining honest limits: monolithic single-graph CUDA-only transformer decode (`kernels/src/decode_graph.cu` is currently a lightweight elementwise graph skeleton rather than a full fused transformer), `num_kv_shared_layers`/`attention_chunk_size`/`mrope_position_ids`/`attn_temperature_tuning` incremental caching, and host-environment limits (no Hopper `sm_90` GPU, no `pwsh` on Linux, offline Windows cross-compile, multi-GB checkpoints not bundled in git, `.github/workflows/ci.yml` protected by `oracle-integrity`).

### Vision & Multimodal Support Matrix (Honest Audit)

All vision, audio, and TTS neural towers store weights natively packed via **`WeightMatrix` (`F32` | `BF16` | `F16` | `Q8_0`)** — avoiding full-tensor FP32 expansion on CPU (**2× less RAM** for `BF16`/`F16`, **>3.5× less RAM** for `Q8_0`). `air-rs run --image` auto-discovers `mmproj-*.gguf` sidecars (`Q8_0` → `BF16` → `F16` → `F32`) or accepts `--mmproj <PATH>`.

| Model Family | Text Tower | Vision / Media Path | Status |
|---|---|---|---|
| **Qwen4 35B-A3B**, **Qwen3.6 / 3.5**, **Qwen3-VL**, **Qwen2.5-VL** | Native (`ArchSpec` + `MRope`) | Pure-Rust PNG/JPEG/BMP/PPM/RGB decode + packed `BF16`/`F16`/`Q8_0` `VisionTower::from_gguf` (`mmproj-*.gguf`) & `from_safetensors` (`visual.*`) + `AudioEncoder::from_safetensors` + continuous embedding fusion (`forward_logits_with_embeds`) | **Natively supported (packed BF16/F16/Q8_0)** |
| **Gemma 4**, **Gemma 3n**, **Llama 4**, **Mistral 3**, **Step3-VL**, **LFM2-VL**, **Zamba2-VL** | Native (`ArchSpec`) | Same packed vision/audio loaders + **`TtsAcousticDecoder::from_safetensors`** (`decoder.*` / `acoustic_decoder.*` / `tts_decoder.*`) | **Natively supported (Vision/Audio/TTS loaders)** |
| **Flux**, **SDXL**, **LTX-Video**, **LLaDA**, **Dream** | N/A (non-AR / diffusion) | **`DiffusionPipeline::from_safetensors`** (`MaskedLm` for `LLaDA`/`Dream`; `FlowMatching` DiT + adaLN-Zero Euler ODE for `Flux`/`SDXL`/`LTX-Video`) | **Natively supported (SafeTensors pipeline)** |

---

## Quantization Support (UQE)

| Family | Supported Formats & Implementations |
|---|---|
| **F1 – Affine Block** | `Q4_0` (quant + dequant), `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` (quant + dequant), `Q2_K`, `Q3_K` (`S`/`M`/`L`), `Q4_K` (`S`/`M`/`L`), `Q5_K` (`S`/`M`/`L`), `Q6_K`, `Q8_K` (`F16`/`BF16` decoded by `air-core` loaders) |
| **F2 – Codebook Vector** | `IQ1_S`, `IQ2_XXS`, `IQ3_XXS`, `IQ4_XS`, `IQ4_NL` + shared-memory LUT CUDA kernel (`gemm_f2_iq_fixed.cu`) |
| **F3 – FP Microscale** | `FP8-E4M3FN` (subnormal + NaN handling), `FP8-E5M2`, `NVFP4`, `MXFP4` (`UE8M0` scale), `MXFP6`, `MXFP8` (`E4M3`/`E5M2`) + CUDA `gemm_f3_fp8.cu` |
| **F4 – Outlier-Split** | `INT8` outlier split, `AWQ` 4-bit packed, `GPTQ` 4-bit packed (`dequantize_gptq_4bit` with `qzeros` & optional `g_idx`) |
| **F5 – Sub-Bit** | `Q1_0_g128` (quant + dequant), `PTQ1_0` (quant + dequant, 5 base-3 trits/byte), `PQ2_0`, `BitNet b1.58`, `Ternary 2-bit`, `NF4` + pipelined CUDA kernel (`gemm_f5_subbit_pipelined.cu`) |
| **F6 – Sparse / Structured** | Block-sparse and `2:4` semi-structured bitmask sparse |

### Loaders, Tokenizers & Chat Templates

- **GGUF (`gguf_parser.rs`):** Full `dequantize_gguf_tensor` dispatch across `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, `Q2_K`–`Q8_K`, `IQ1_S`–`IQ4_NL`, `TQ1_0`, `TQ2_0`, `Q1_0_g128`, `PTQ1_0`, `PQ2_0`, and `MXFP4`. Uses collision-free canonical upstream `ggml_type` IDs (`0..=20`, `24=I8`, `25=I16`, `26=I32`, `27=I64`, `28=F64`, `29=IQ1_M`, `30=BF16`, `34=TQ1_0`, `35=TQ2_0`, `39=MXFP4`) plus PrismML Bonsai IDs (`41=Q1_0_g128`, `42/142=PQ2_0`, `143=PTQ1_0`).
- **SafeTensors (`safetensors.rs`):** Single and sharded loading for `F32`, `F16`, `BF16`, `I32`, `I16`, `I8`, `U8`/`BOOL`, `F8_E4M3`, and `F8_E5M2`, plus paired scale tensor resolution (`.weight_scale_inv`, `.weight_scale`).
- **Tokenizers & Chat Formatting:** HuggingFace `tokenizer.json` loader (`load_hf_tokenizer`) covering BPE, SentencePiece Viterbi, Tiktoken, and WordPiece, plus `ChatTemplateFormatter::format_for_model` (`ChatML`, `Llama3`, `Gemma`, `DeepSeek`, `Harmony`, `Mistral`, `Auto`).

---

## Infinite Context Engine (ICE)

- **Hybrid & loop-aware paging (`paged_cache.rs`):** `blocks_for_layer(seq_id, layer)` returns `None` for recurrent/conv layers (`GatedDeltaNet`, `Mamba2`, `LightningAttn`, `ShortConv`) and KV-shared tail layers (`num_kv_shared_layers`), eliminating redundant KV VRAM allocation, while `with_loop_schedule` allocates distinct per-pass KV slots across looped core layers (`inkling2_loop`).
- **Multi-tenant `RadixCacheTree` (`radix_tree.rs`):** prefix insertion, edge splitting, tenant isolation, pinning, and `LRU`/`LFU` eviction with COW block reference counting.
- **KIVI Q4 compression (`kivi_compression.rs`):** per-channel key + per-token value 4-bit quantization and dequantization.
- **`ResourceGovernor` (`sinks.rs` + `spill_dma.rs`):** `Optimal -> Pressure -> Spilling -> Recovered` state machine coordinating Attention Sinks and NVMe spill files.

---

## Hardware Backends & Zero-Toolkit PTX

`air-hal` embeds portable `compute_80` PTX (`kernels/ptx/compute_80.ptx`, ~712 KB raw text) compiled from 21 CUDA source files (`kernels/src/*.cu` + `kernels/src/reference/*.cu`) and JIT-compiles at runtime through the NVIDIA driver (`cuModuleLoadDataEx`). `libair_kernels.so` (`sm_86` CUBIN + fatbin) is also supported for local profiling builds via `python3 scripts/build_kernels.py`.

---

## Speculative Decoding

Nine strategies live in `crates/air-engine/src/speculative/` and are wired through `ExecutionEngine::step_speculative` with `TreeAttention::verify_draft`, automatic disabling below a 20% rolling acceptance rate, and a shared SafeTensors checkpoint loader (`--draft-model <PATH>`):

| Drafter / Method | Code Location | Checkpoint Weight Support | Status |
|---|---|---|---|
| **N-gram** | `ngram.rs` | Training-free (`has_real_weights() == true`) | **Natively supported** |
| **Lookahead** | `lookahead.rs` | Training-free Jacobi n-gram cache (`record_jacobi_window`, `has_real_weights() == true`) | **Natively supported** |
| **MTP (Multi-Token Prediction)** | `mtp.rs` + `forward_mtp_logits` | Native `mtp.layers.*` from main model + SafeTensors loader (`--draft-model`) | **Natively supported** |
| **EAGLE-2** | `eagle.rs` + `eagle2_draft.cu` | SafeTensors loader (`eagle.*` / `fc.*`) + CUDA kernel hook | **Natively supported** |
| **EAGLE-3** | `eagle3.rs` | Multi-layer `[low, mid, high]` fusion + `set_multilayer_hidden` + SafeTensors loader (`eagle3.*` / `fc.*`) | **Natively supported** |
| **DFlash (v1)** | `dflash.rs` | Single-pass block-diffusion drafter + SafeTensors loader (`dflash.*`) | **Natively supported** |
| **DFlash 2** | `dflash2.rs` | Two-tap grouped dynamic convolutions + pairwise top-k Viterbi DP path selector + SafeTensors loader (`dflash2.*`) | **Natively supported** |
| **DSpark** | `dspark.rs` | SafeTensors loader (`dspark.*`, infers arbitrary bottleneck rank) | **Natively supported** |
| **Medusa** | `medusa.rs` | SafeTensors loader (`medusa_head.*` / `medusa.heads.*`) | **Natively supported** |

> *Trained weights note:* Without `--draft-model <PATH>` (or embedded `mtp.layers.*` weights), parametric drafters fall back to deterministic initialized weights (`has_real_weights() == false`) so pipelines stay runnable end-to-end.

## Cross-Platform Native Support (Linux, macOS, Windows)

| Platform | CI Test & Release Targets | Key Native Integrations | Host Verification Status |
|---|---|---|---|
| **Linux** (`x86_64`, `aarch64`) | `ubuntu-latest`, `ubuntu-24.04-arm`, `manylinux_2_28` | `libcuda.so.1` + embedded PTX, `libamdhip64.so`, `libc::mmap`, `/proc/meminfo`, `std::os::unix::fs::FileExt`, `AVX-512F`/`AVX2`/`NEON` | **Verified locally** (clippy `-D warnings` + full tests + release build) |
| **macOS** (`arm64`, `x86_64` `universal2`) | `macos-latest`, `macos-14` (`xcrun metal` `.metallib`), `macos-13` smoke | `Metal.framework` + `libobjc.A.dylib`, `sysctl -n hw.memsize`, `libc::mmap`, `std::os::unix::fs::FileExt`, `NEON` | **Wired in code & CI/Release** (offline Linux host lacks `bitflags 1.3.2` cache & macOS `cc` for `ring`) |
| **Windows** (`x86_64-pc-windows-msvc`) | `windows-latest` CI & release wheels | `nvcuda.dll` / `cudart64_12.dll`, `amdhip64_6.dll` / `amdhip64.dll`, `GlobalMemoryStatusEx`, `std::os::windows::fs::FileExt`, `std::fs::read` fallback for `PackedWeightStore`, `USERPROFILE` home lookup | **Wired in code & CI/Release** (offline Linux host lacks `windows-link` / `gl_generator` cache) |

---

## Verification & Oracle Stack (G1–G7)

Protected oracle paths are guarded in `.github/CODEOWNERS` and enforced on PRs via `.github/workflows/ci.yml`:

| Gate | Scope | Entry Point |
|---|---|---|
| **G1 – Physics** | Calibrated device peaks (fail-closed if uncalibrated), DRAM BW ceiling, cycle/duration units consistency (<5%), register spill == 0, `verify_work_done` (>=95% required MACs) | `./target/release/air-bench --peak-check` |
| **G2 – Numerics** | `max_abs_diff < 2e-2` & `max_rel_diff < 5e-3` across 7 frozen + 7 latest SafeTensors fixtures | `python3 .automation/oracles/g2_verify.py` / `cargo test -p air-engine` |
| **G3 – Quality** | Perplexity vs reference (`|ours - ref| < 0.05` at 512 ctx) & 8K/32K hybrid drift (`|ours - ref| < 0.10`) | `.automation/oracles/g3_perplexity.sh` / `air-rs perplexity` |
| **G4 – Perf & Bisect** | Baseline regression gate (max 5%) + automated `git bisect` | `.automation/oracles/perf_gate.py` / `scripts/perf_bisect.sh` |
| **G5 – Safety** | 10,000 deterministic fuzz iterations over 6 parsers/FSMs + ASAN | `bash .automation/oracles/run_fuzz.sh` |
| **G6 – Packaging** | Multi-OS/Python wheel matrix & import/inference smoke | `.github/workflows/release.yml` |
| **G7 – Supply Chain** | License (`MIT OR Apache-2.0`), `cargo deny`, `cargo audit`, `CODEOWNERS` | `.github/workflows/deps-audit.yml` |

---

## Measured Hardware Profile (Ryzen 5 7600 + RTX 3060)

Every figure and chart below was executed directly on **AMD Ryzen 5 7600 (6C/12T, AVX-512F/VNNI/BF16, 23 GiB RAM)** + **NVIDIA GeForce RTX 3060 12GB (CC 8.6, 28 SMs, 2304 KiB L2 reported by driver / 3 MiB spec, 192-bit GDDR6, 360.05 GB/s theoretical, driver 621.24)** using `rustc 1.99.0-nightly`, `air-bench` (`cudaEventSynchronize` + G1 physics validation), and `./target/release/air-rs`. Charts are regenerated directly from live JSON/TOML/oracle outputs via `python3 scripts/generate_readme_charts.py`.

<p align="center">
  <img src="assets/quant_roofline.svg" alt="RTX 3060 Decode Efficiency and Exact Codec Memory Footprint" width="100%">
</p>
<p align="center">
  <img src="assets/bench_decode_kernels.svg" alt="RTX 3060 Quantized Decode GEMV Latency" width="100%">
</p>
<p align="center">
  <img src="assets/bench_engineering_gains.svg" alt="RTX 3060 Silicon Peaks and KIVI Gains" width="100%">
</p>
<p align="center">
  <img src="assets/bench_g2_accuracy.svg" alt="G2 Golden Numerics Parity" width="100%">
</p>

### Calibrated Silicon Peaks (`.automation/peaks.toml`)

| Microbenchmark | Theoretical Peak | Calibrated Observed |
|---|---|---|
| Device-to-Device Copy (128 MiB) | 360.05 GB/s | **320.00 GB/s** |
| FP16 Tensor Core HMMA (`mma.sync.m16n8k16`) | 25.48 TFLOPS | **24.95 TFLOPS** |
| L2 Read Bandwidth (`ld.global.cg`) | — | **833.08 GB/s** |

### CPU Release Engine & Memory Bandwidth (`./target/release/air-rs bench`, Verified)

| Measurement | Shape / Model | Measured |
|---|---|---|
| CUDA 32 MiB D2D Copy | 32 MiB (`air-rs bench`) | **0.205 ms avg · 327.19 GB/s** |
| Scalar `f32` baseline *(before)* | `tests/fixtures/llama` (64d, 50 tok) | 583.31 tok/s (0.086 s) |
| Un-tuned 262K thread threshold *(caught & fixed)* | `tests/fixtures/llama` (64d, 50 tok) | 109.20 tok/s (0.458 s) |
| **Tuned AVX-512F FMA (`>=8M` MACs threshold)** | `tests/fixtures/llama` (64d, 50 tok) | **2,378.52 tok/s (0.021 s, 4.08× faster)** |
| Tuned AVX-512F FMA | In-memory 256d engine (100 tok) | **6,631.08 tok/s (0.015 s)** |
| Perplexity (`README.md`, 4 chunks, ctx=64) | `tests/fixtures/llama` | `423.177384` (vs `423.177395` scalar) |

> *Honest fixture scope note:* `tests/fixtures/*` are 64-dim golden verification fixtures, not 7B–27B real-weight models. They verify end-to-end architecture loading, forward execution, numerics parity, and relative CPU dispatch speedups rather than full-scale LLM wall-clock generation speed.

### Verified Latest Local Model Fixtures (`./target/release/air-rs run`, Release, CPU)

| Model Fixture | Architecture | 4-Token Wall Time | Throughput |
|---|---|---:|---:|
| `bonsai25` | `prism_hadamard_qwen35` (GDN + Hadamard) | 0.012 s | 336.05 tok/s |
| `gemma4` | `gemma4` (SWA + PLE + KV share) | 0.005 s | 844.92 tok/s |
| `llama4` | `llama4` (iRoPE + MoE) | 0.010 s | 382.89 tok/s |
| `gpt_oss` | `gpt_oss` (Sinks + SwiGLU limit) | 0.005 s | 758.75 tok/s |
| `glm5` | `glm5` (DSA + MLA + MoE) | 0.004 s | 1,026.70 tok/s |
| `lfm2` | `lfm2` (ShortConv hybrid) | 0.004 s | 1,020.40 tok/s |
| `inkling2` | `inkling2_loop` (Looped core) | 0.014 s | 286.01 tok/s |

### G1 Physics Audit: Prefill `v2` (Rejected) vs `v3` (Verified)

<p align="center">
  <img src="assets/bench_prefill_audit.svg" alt="G1 Physics Gate Audit: prefill_v2 rejected vs prefill_v3 verified" width="100%">
</p>

Running `--verify-v2-fails` confirms why `gemm_f1_q4_prefill_v2` was invalid: `BLOCK_SIZE=128` (4 warps) mismatched `WARPS_M=4, WARPS_N=2` (8 warps), leaving columns `[bn+64..bn+128)` all zeros and executing only **2,097,152 / 4,194,304 (50.0%)** required MMA instructions (`avg_us = 35753.15 µs`).

`gemm_f1_q4_prefill_v3.cu` (`BLOCK_SIZE=256`, 8 warps, `TILE_K=32`, full K-loop) executes all **4,194,304** required MMA instructions, passes GPU-vs-CPU accuracy (`max_diff = 0.000893`), and passes G1 at **`15886.01 µs` (`1.081 TFLOPS`)** on `M=512, N=4096, K=4096` (unoptimized baseline ready for G1/G2-gated tiling/pipelining tuning).

### Real CUDA Kernel Measurements (`kernel_profile.json`, Release Build, `G1_PEAK_CHECK_PASSED`)

| Kernel | Shape | Avg Time (µs) | BW (GB/s) | TFLOPS |
|---|---|---:|---:|---:|
| `gemm_f1_q4_1x4096x4096` | M=1, N=4096, K=4096 | 2946.29 | 3.6 | 0.011 |
| `gemm_f1_q4_prefill_v3_512x4096x4096` | M=512, N=4096, K=4096 | 15842.10 | 1.2 | 1.084 |
| `gemm_f1_q8_1x4096x4096` | M=1, N=4096, K=4096 | 226.01 | 78.9 | 0.148 |
| `gemm_f2_iq_fixed_1x4096x4096` | M=1, N=4096, K=4096 | 1535.78 | 11.6 | 0.022 |
| `gemm_f3_fp8_1x4096x4096` | M=1, N=4096, K=4096 | 1304.31 | 13.7 | 0.026 |
| `gemm_f5_subbit_pipelined_1x4096x4096` | M=1, N=4096, K=4096 | **147.87** | **35.6** | **0.227** |
| `flash_attn_32h_4096seq_128d` | Heads=32, Seq=4096, HeadDim=64 | 994.63 | 33.7 | 0.034 |
| `fused_attn_kivi_write_32h_4096seq` | Heads=32, Seq=4096, HeadDim=128 | 46401.54 | 1.8 | 0.001 |
| `fused_attn_kivi_write_v2_32h_4096seq` | Heads=32, Seq=4096, HeadDim=128 | **18181.94** | **4.6** | **0.004** |
| `cuda_decode_graph_replay_32layers` | 32 layers (captured replay) | 2247.78 | 31.4 | 0.031 |
| `eagle2_draft_k4_h4096` | Gamma=4, HidDim=4096, Vocab=32000 | 298177.88 | 3.6 | 0.004 |
| `tree_attn_verify_k4_seq4096` | K=4, Seq=4096, HeadDim=128 | 1528.57 | 1.4 | 0.005 |
| `spec_decode_eagle2_32l_k4_ar75pct` *(analytical formula from measured kernels)* | 32L, K=4, AR=75% | 324999.98 | 9.8 | 0.026 |

---

## Next-Gen Inference Research Modules (v2.1.0)

Implemented library modules & tests directly inside the workspace:
- **TurboQuant (Google Research, ICLR 2026) — `air-ice::kivi_compression::TurboQuantCompressor`:** Hadamard-rotated 3-bit Lloyd-Max MSE scalar quant + 1-bit QJL residual sign projection (`~4.5 bpw`, preserves channel outliers at cosine `> 0.97`)
- **EAGLE-3 (SafeAI / MSR, 2025) — `air-engine::speculative::Eagle3Strategy`:** Multi-layer `[low, mid, high]` feature fusion + direct token prediction head (`--speculative eagle3` in CLI & TUI palette)
- **DuoAttention (ICLR) — `air-ice::paged_cache::HeadCacheRole`:** Per-head Retrieval (full KV) vs Streaming (sink + sliding window) budgets (`> 3.6×` KV token cut at 32K ctx with 8/32 retrieval heads)
- **XAttention (2025) — `air-core::ops::forward::xattention_antidiagonal_scores`:** Strided antidiagonal block-importance scoring + energy-threshold block pruning
- **Dual Attention Residuals (DAR, 2026) — `Flags::ATTN_RESIDUAL`:** Bounded reciprocal cross-stream residual retrieval inside `ArchForwardEngine::forward_hidden`
- **KTransformers / PowerInfer-2 MoE Co-Compute — `air-engine::moe_offload::HybridMoePlacement`:** Hot experts in VRAM, cold routed experts evaluated directly in host RAM via AVX-512F/AVX2/NEON `dot_f32_fast`

**End-to-end wiring completed in v2.1.0:**
- **Persistent incremental KV cache (`SessionCache`):** `ArchForwardEngine::forward_next_token_cached` wired into both `ExecutionEngine::step_speculative` (eliminating duplicate `forward_hidden` + `forward_logits` passes and `O(N²)` full-history recompute on causal `Sdpa`/`SlidingWindow` layers) and `DecodeExecutor::decode_token`.
- **Zero-copy `mmap` packed weights (`PackedWeightStore` + `ExecutionEngine::open_gguf_packed`):** Keeps `F32`/`F16`/`BF16`/`Q4_0`/`Q8_0` tensors packed via POSIX `mmap` with fused tile-by-tile `matvec_f32` (`>7×` lower footprint vs `f32` for `Q4_0`).
- **Real quantized CUDA decode & multi-layer graph (`MultiLayerMatmulGraph` + `run_gpu_q4_gemv`):** Packs nibble-interleaved 4-bit weights and replays captured multi-layer Q4 decoder graphs with dynamic `d_pos` directly on RTX 3060 (fixed inter-block GQA race in `mg_kv_append_attn_dyn_kernel` and async stack DMA in `replay_multilayer_matmul_graph`; bit-identical across 18 fresh engine runs).
- **Jitter-resistant peak calibration (`air-bench::measure::peak_time_kernel`):** Clock warmup + best-of-5 timed bursts eliminated transient WSL/driver L2/HMMA scheduling stalls (verified 3× back-to-back: `l2=873.85–924.25 GB/s`, `hmma=26.37–27.71 TFLOPS`, `memcpy=324.18–330.14 GB/s`).

Next major milestone: extend device-resident multi-layer CUDA Graph capture to recurrent mixers (`GatedDeltaNet`, `Mamba2`, `Rwkv`, `Mla`) and fuse remaining host-side non-linear ops on batched prefill.

---

## Quick Start

```bash
# Build workspace in release mode
cargo build --release

# Profile hardware (CUDA + CPU)
./target/release/air-rs system

# Run inference (directory with config.json + model.safetensors, or .gguf)
./target/release/air-rs run tests/fixtures/llama --prompt "Hello, world!" --temperature 0.0 --speculative eagle

# Compute normalized BERT/BGE/E5 embeddings
./target/release/air-rs embed tests/fixtures/bert --input "1,2,3,4" --pooling mean

# Evaluate perplexity
./target/release/air-rs perplexity tests/fixtures/llama --file README.md --context 512 --chunks 4

# Re-quantize SafeTensors or GGUF weights (Q4_0, Q8_0, Q1_0_g128, PTQ1_0 1.75 bpw)
./target/release/air-rs quantize tests/fixtures/llama quantized_ptq1.bin --format PTQ1_0

# Verify the entire monorepo (Rust + Python + 5 integrations + G2 + agent loop)
bash scripts/verify_monorepo.sh   # or: just monorepo

# Regenerate README SVG charts from live JSON/TOML/oracle outputs
python3 scripts/generate_readme_charts.py

# Start HTTP or HTTPS server
./target/release/air-rs serve --port 8080 --model tests/fixtures/llama
./target/release/air-rs serve --port 8443 --model tests/fixtures/llama --tls-cert cert.pem --tls-key key.pem

# Run G1 physics-gated CUDA benchmark
./target/release/air-bench --peak-check --json kernel_profile.json
```

---

## CLI Reference

```
air-rs <COMMAND>

Commands:
  tui         Launch the unified 10-view Air.rs terminal UI (default on TTY)
  run         Interactive chat or one-shot completion
  embed       Compute embeddings for encoder models (mean, cls, last)
  perplexity  Evaluate cross-entropy perplexity on a text/token file
  serve       Start OpenAI/Anthropic-compatible HTTP/HTTPS REST server
  bench       Real CUDA-event & engine benchmark
  system      Profile GPU/CPU hardware capabilities
  pull        Resolve cached, URL, or HuggingFace Hub (`org/repo/file`) model files
  quantize    Re-quantize model tensors into any supported F1–F6 catalog format
  tune        Run Strata-style 6-candidate sweep and save winner to ~/.air-rs/tuning.json
  plan        Show optimal GPU VRAM / CPU SIMD / System RAM / NVMe SSD placement plan for any model

Global option: --no-tui (force headless CLI when invoked with no subcommand)
```

Key `run` flags: `--prompt` (`-p`), `--system`, `--temperature` (`-t`), `--top-k`, `--top-p`, `--max-tokens`, `--json-schema`, `--backend` (`-b`: `auto|cuda|rocm|metal|wgpu|cpu`), `--speculative` (`auto|eagle|eagle3|dspark|dflash|dflash2|mtp|medusa|lookahead|ngram`), `--draft-model`, `--image`, `--mmproj`, `--audio`, `--video`.

Key `serve` flags: `--port` (`-p`), `--model` (`-m`), `--tls-cert`, `--tls-key`, `--api-key`, `--rate-limit-rpm`.

---

## HTTP / HTTPS Server & Embeddings

- `POST /v1/chat/completions` — OpenAI chat completions; supports real SSE streaming (`"stream": true`) — used by `OpenCode`, `Cline`, `omp`, `pi`, `Hermes`, `OpenClaw`, `Aider`, `Continue.dev`, `Roo Code`, `Kilo Code`, `Goose`, `Zed`, `OpenHands`
- `POST /v1/responses` — OpenAI Responses API adapter (`wire_api = "responses"`) — used by `Codex CLI`
- `POST /v1/messages` — Anthropic Messages API adapter (`ANTHROPIC_BASE_URL` without `/v1`) — used by `Claude Code`
- `POST /v1/embeddings` — OpenAI embeddings (`mean`, `cls`, `last` pooling; L2 normalization enabled by default)
- `GET /v1/models` — Reports loaded model ID
- `GET /health` — Health check endpoint
- Optional `--tls-cert` + `--tls-key` (`rustls` + `tokio-rustls`), Bearer `--api-key`, and `--rate-limit-rpm` token-bucket throttling.

---

## Python Bindings & Integrations

Extension crate: `crates/air-python` (3.6 MB release `.so` with embedded `compute_80` PTX):

```python
import air_rs

engine = air_rs.Engine("tests/fixtures/llama")
print(engine.generate("Hello!", max_tokens=16, temperature=0.0))

# Local embeddings without PyTorch
vec = air_rs.embed([1, 2, 3, 4], model_path="tests/fixtures/bert", pooling="mean", normalize=True)

# Optional HTTPS server
# air_rs.start_server(8443, model_path="tests/fixtures/llama", tls_cert="cert.pem", tls_key="key.pem")
```

Set `AIR_RS_NO_UPDATE_CHECK=1` (or `CI=1`) to disable the non-blocking 24h cached update check.

Downstream ecosystem packages live under `integrations/` (all aligned to `v2.1.0`):
- `integrations/langchain-air-rs` (`ChatAirRS`, `AirRSEmbeddings`)
- `integrations/llama-index-llms-air-rs` (`AirRS`, `AirRSEmbedding`)
- `integrations/pytest-air-rs` (`air_rs_engine`, `air_rs_server` fixtures)
- `integrations/air-rs-openai-shim` (`OpenAI`, `patch_openai`)
- `integrations/air-rs-hf` (`AutoModelForCausalLM`, `AutoTokenizer`)

---

## C / C++ Integration

```bash
cargo build --release -p air-ffi
# Produces: target/release/libair.so, target/release/libair.a
# Header:   crates/air-ffi/air.h
```

```c
#include "air.h"

AirEngineHandle* h = air_engine_init("tests/fixtures/bert", "{\"max_tokens\":4,\"temperature\":0.0}");
uint32_t tokens[4] = {1, 2, 3, 4};
float emb[128];
int32_t dim = air_engine_embed(h, tokens, 4, 0, 1, emb, 128);
char buf[512];
air_engine_generate(h, "Hello", buf, sizeof(buf));
air_engine_free(h);
```

---

## Building from Source

- Rust toolchain pinned in `rust-toolchain.toml` (`nightly-2026-08-01`)
- Optional CUDA Toolkit `>= 12.0` (`nvcc`) only when rebuilding PTX/CUBIN kernels via `python3 scripts/build_kernels.py`

```bash
git clone https://github.com/SunayHegde2006/Air.rs
cd Air.rs
cargo build --release
just monorepo   # fmt, clippy -D warnings, cargo test, air-python, 5 integrations, G2, agent loop
just charts     # regenerate README SVGs from kernel_profile.json, peaks.toml, and g2_verify.py
```

---

## Migration from v1.3.0

See [MIGRATION.md](MIGRATION.md) for the complete v1.3.0 -> v2.0.0 CLI, Python, HTTP, and Rust crate mapping. To pin the previous major line in Python: `pip install "air-rs<2"`.

---

## License

Air.rs is dual-licensed under [MIT License](LICENSE-MIT) and [Apache 2.0 License](LICENSE-APACHE).

---

## AI Use Disclaimer

Air.rs is an open-source software project. Portions of the code and documentation in this repository were authored or refined with the assistance of AI development tools. Users are encouraged to review, test, and evaluate the engine in their own target environments before deploying to production.
