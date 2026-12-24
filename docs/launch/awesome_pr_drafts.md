# Ready-to-Submit Awesome List PR Snippets (Local Drafts — Not Yet Submitted)

> **Note:** Per instructions, nothing has been pushed to GitHub, PyPI, or crates.io. Copy these exact single-line entries when opening PRs after tagging `v2.1.0`.

## 1. `rust-unofficial/awesome-rust` (`Machine learning` / `CLI`)
```markdown
* [Air.rs](https://github.com/SunayHegde2006/Air.rs) - Hardware-native quantized LLM and embedding inference engine with a 5-view `ratatui` TUI, hybrid KV cache, and OpenAI-compatible HTTP/HTTPS server.
```

## 2. `hannibal046/awesome-llm` / `eugeneyan/open-llms` (`Inference`)
```markdown
* **[Air.rs](https://github.com/SunayHegde2006/Air.rs)** — Rust LLM inference engine featuring `PTQ1_0` (1.75 bpw) ternary & `Q1_0_g128` sub-bit codecs, TurboQuant KV compression, EAGLE-3/MTP speculative decoding, DuoAttention head budgets, and automated G1 physics verification on RTX 3060.
```

## 3. `ratatui/awesome-ratatui` (`AI / LLM`)
```markdown
- [Air.rs](https://github.com/SunayHegde2006/Air.rs) - 5-view terminal workspace for local LLM chat streaming, HuggingFace model discovery, quantization (`Q4_0`/`Q8_0`/`Q1_0_g128`/`PTQ1_0`), embedded OpenAI server control, and perplexity/embedding evals.
```

## 4. `awesome-quantization` / `awesome-gguf` (`Runtimes`)
```markdown
- [Air.rs](https://github.com/SunayHegde2006/Air.rs) - Unified 6-family quantization runtime (F1 Affine, F2 IQ, F3 FP8/MXFP/NVFP4, F4 AWQ/GPTQ, F5 Sub-bit `PTQ1_0` 1.75 bpw & `Q1_0_g128`, F6 Sparse) with SafeTensors/GGUF loaders and `TurboQuant` KV compression.
```

## 5. `Show HN` Launch Draft (Zero Karma Required — Post Tue–Thu 13:00–15:00 UTC)
- **Title:** `Show HN: Air.rs – Rust LLM engine with 1.75-bit ternary quants, hybrid KV cache, and built-in TUI`
- **URL:** `https://github.com/SunayHegde2006/Air.rs`
- **First comment highlights:**
  - Lead with the **real rejected `prefill_v2` Tensor Core bug (50.0% MMA work)** caught by the G1 physics gate vs verified `prefill_v3` (`15.89 ms`, `1.081 TFLOPS`).
  - Share exact Ryzen 5 7600 + RTX 3060 measured numbers and honest caveat that `air-engine` runs CPU AVX-512F `f32` today while `air-bench` / `air-hal::cuda` execute the CUDA kernels directly.
  - Link `scripts/verify_monorepo.sh` and `python3 scripts/generate_readme_charts.py` so anyone can reproduce every single number.

## 6. Local Publish Readiness Commands (Run Only When You Decide to Publish)
```bash
# Dry-run checks (do NOT publish until you authorize!)
cargo package --list -p air-cli
python3 -m pip install --no-deps --no-build-isolation --dry-run crates/air-python
```

