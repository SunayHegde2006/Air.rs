# Changelog

All notable changes to Air.rs will be documented in this file.

## [2.1.0] - 2026-12-21

### Added
- Unified 5-view `ratatui` Terminal UI (`air-rs` auto-launches on TTY; `--no-tui` for headless CLI) matching `assets/banner-github.png` palette (`#181820` Obsidian, `#282830` Surface, `#E74D07` Flame, `#F57C20` Ember) with `NO_COLOR`, OSC 52 clipboard, command palette (`Ctrl+P`), Chat/Models/Quantize/Server/Bench views, and `TerminalGuard`.
- Runtime-dispatched CPU SIMD `dot_f32_fast` (`AVX-512F` → `AVX2+FMA` → `NEON` → 4-way scalar) with `std::thread::scope` parallelism tuned at `>= 8M` MACs (verified **4.08×** faster on `tests/fixtures/llama`, `583.31 → 2,378.52 tok/s`).
- 6 research modules: `TurboQuantCompressor` (`air-ice`), `HeadCacheRole` DuoAttention (`air-ice`), `Eagle3Strategy` (`air-engine`, `--speculative eagle3`), `HybridMoePlacement` (`air-engine`), `xattention_antidiagonal_scores` (`air-core`), and `Flags::ATTN_RESIDUAL` DAR (`air-core`).
- `SessionCache` + `ArchForwardEngine::forward_next_token_cached` wired into `ExecutionEngine::step_speculative` and `DecodeExecutor::decode_token` (eliminating duplicate forward passes and `O(N²)` full-history recompute on causal `Sdpa`/`SlidingWindow` layers).
- Zero-copy `mmap` `PackedWeightStore` (`air-core/src/ops/packed_store.rs`) and `ExecutionEngine::open_gguf_packed` for `F32`/`F16`/`BF16`/`Q4_0`/`Q8_0` (`>7×` smaller than `f32` for `Q4_0`).
- Real quantized CUDA decode GEMV (`GpuQ4Matrix`, `pack_q4_for_gpu`, `run_gpu_q4_gemv`, `DecodeExecutor::quantized_matvec_gpu`) executing `launch_gemm_f1_q4` on RTX 3060 with RAII device buffers.
- 2025/2026 presets & 25+ GGUF architecture aliases (`falcon_h1`, `gemma3n`, `gemma4`, `glm5`, `minimax_m1`, `rwkv6`/`rwkv7`, `modernbert`, `qwen3_omni`, `bonsai25`, `inkling2`, `llama4`, `gpt_oss`, `lfm2`), plus `<0xXX>` byte-fallback tokenizer decoding and `Glm`/`Kimi`/`Llama4`/`Gemma4` chat templates.
- Editorial SVG architecture diagram (`assets/architecture.svg`), dual-panel `assets/quant_roofline.svg`, refreshed WCAG-AA benchmark SVGs via `scripts/generate_readme_charts.py`, `cargo-binstall` metadata in `crates/air-cli/Cargo.toml`, `scripts/verify_monorepo.sh`, `just monorepo`, and `just charts`.

### Fixed
- Stabilized `air-bench::measure::calibrate_peaks` via `peak_time_kernel` (clock warmup + best of 5 bursts), eliminating transient WSL/driver L2/HMMA jitter (verified 3/3 back-to-back).
- Fixed `install.sh` / `install.ps1` / `uninstall.sh` / `uninstall.ps1` (updated to `v2.1.0`, build `-p air-cli` and copy `air-rs`, real `wget` fallback, idempotent PATH updates, `--keep-data`, custom `AIR_INSTALL_DIR` scoping).
- Fixed 3D MoE tensor double-copy in `ExecutionEngine::from_gguf`, fixed `dequantize_q4_0_nibble_block` / `dequantize_q8_0_blocks` call sites in `packed_store.rs`, fixed SVG label/footer overlaps caught by 2× PNG inspection and `self_check.py`, and synced `cli.rs` `--speculative` help with `eagle3`.
- Aligned all 11 Rust crates, `air-python`, and 5 `integrations/*` packages at `2.1.0`; pruned dead legacy code and unused dependencies.

## [2.0.0] - 2026-12-05

### Added
- 11-crate modular Rust workspace (`air-core`, `air-hal`, `air-uqe`, `air-ice`, `air-mie`, `air-engine`, `air-server`, `air-cli`, `air-ffi`, `air-python`, `air-bench`).
- Primitive-based `ArchSpec` composition (`Mixer`, `KvSharing`, `Position`, `Norm`, `NormPlace`, `Ffn`, `Router`, `Gate`, `LogitXform`, `Flags`, `LayerPattern`) supporting Llama, Gemma 2/3, Qwen3/Qwen3-Next, DeepSeek-V2, Mamba-2, and BERT embeddings.
- v1.3.0 feature parity restored: single/sharded SafeTensors loader, GGUF tensor payload & tokenizer extraction, `MultiLoraPool`, multi-tenant `RadixCacheTree`, `ExpertRouter`, `GatedDeltaNet`, `dequantize_ternary_utwf`, Metal kernel source (`air_kernels.metal`), and `rustls`/`tokio-rustls` TLS/HTTPS server.
- Hybrid-aware `PagedKvCache::blocks_for_layer` allocating 0 KV blocks for `GatedDeltaNet`, `Mamba2`, and `LightningAttn` layers.
- Real CUDA HAL (`cudaMalloc`, `cudaEventSynchronize`, `CudaStreamManager` L2 persistence, `CudaDecodeGraph`, and `PtxKernelBundle` loading embedded `compute_80.ptx` via `cuModuleLoadDataEx` without a runtime CUDA toolkit).
- `gemm_f1_q4_prefill_v3.cu` (8 warps, `BLOCK_SIZE=256`, full K-loop), `gated_deltanet.cu`, `swa_attention.cu`, and restored reference baselines (`kernels/src/reference/`).
- Oracle gates G1–G7: `air-bench` physics/work-accounting (`--peak-check`, `--verify-v2-fails`), sha256-manifested SafeTensors golden fixtures (`g2_verify.py`), `g3_perplexity.sh`, `perf_gate.py`/`perf_bisect.sh`, 10,000-case ASAN fuzzing (`fuzz_safety`), 8 GitHub Actions workflows, 5 downstream Python integration packages (`integrations/*`), `.automation/agent_loop.py`, and `MIGRATION.md`.

### Changed / Fixed
- Retracted invalid prefill/decode projections (`123.5 tok/s`, `32.10 µs` prefill, `98.5%` BW) replaced by verified `cudaEventSynchronize` RTX 3060 measurements and calibrated `.automation/peaks.toml`.
- Added `/v1/embeddings`, wired SSE streaming & API key/rate-limit middleware in `air-server`, added `air_engine_embed` to `air-ffi`, `air_rs.embed()` + opt-out 24h update check in `air-python`, and `embed`/`perplexity`/real `quantize` to `air-cli`.
