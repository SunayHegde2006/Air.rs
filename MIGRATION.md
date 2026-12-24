# Migration Guide: Air.rs v1.3.0 -> v2.0.0

Air.rs v2.0.0 is a ground-up 11-crate architectural rewrite designed around hardware-native execution, `ArchSpec` model composition, Universal Quantization Engine (UQE), Infinite Context Engine (ICE), and verified numeric/physics gates (G1–G7).

If you require v1.3.0 APIs during transition, pin the previous major line:

```bash
pip install "air-rs<2"
```

---

## CLI Flag & Command Mapping

| v1.3.0 | v2.0.0 | Notes |
| :--- | :--- | :--- |
| `air-rs run <model> -p "..."` | `air-rs run <model> --prompt "..."` | Same core command; zero-config hardware selection |
| `--system`, `--temperature`, `--backend` | `--system`, `--temperature`, `--backend` | Wired into `ArchForwardEngine` + `Sampler` |
| `--speculative` | `--speculative <strategy>` | Supports `auto`, `eagle`, `dspark`, `dflash`, `mtp`, `medusa`, `lookahead`, `ngram` |
| `--image`, `--audio`, `--video` | `--image`, `--audio`, `--video` | Multimodal ingestion via `air-mie` |
| `air-rs serve --tls-cert ... --tls-key ...` | `air-rs serve --port 8080 --tls-cert ... --tls-key ...` | TLS/HTTPS via `rustls` + `tokio-rustls` |
| *N/A* | `air-rs embed <model> --input "..."` | Encoder/embedding extraction (BERT/BGE/E5) |
| *N/A* | `air-rs perplexity <model> --file ...` | Cross-entropy perplexity evaluation (G3) |
| `air-rs bench` | `air-rs bench` / `air-bench --peak-check` | Real CUDA-event timing + G1 physics verification |
| `air-rs quantize` | `air-rs quantize <in> <out> --format Q4_0\|Q8_0` | Real UQE weight quantization |

---

## Python API (`air_rs`)

| v1.3.0 | v2.0.0 |
| :--- | :--- |
| `from air_rs import Engine` | `from air_rs import Engine, embed, start_server` |
| `Engine(path).generate(prompt, max_tokens)` | `Engine(path).generate(prompt, max_tokens=32, temperature=0.7)` |
| *N/A* | `Engine(path).embed(tokens, pooling="mean", normalize=True)` |
| *N/A* | `air_rs.embed(tokens, model_path=..., pooling="mean")` |
| `start_server(port)` | `start_server(port=8080, model_path=None, tls_cert=None, tls_key=None)` |

Set `AIR_RS_NO_UPDATE_CHECK=1` (or `CI=1`) to disable the non-blocking 24-hour PyPI update notification.

---

## HTTP Server Endpoints

- `POST /v1/chat/completions` — OpenAI-compatible completion with real SSE streaming when `"stream": true`
- `POST /v1/embeddings` — OpenAI-compatible embeddings (`mean` / `cls` / `last` pooling, L2-normalized)
- `GET /v1/models` — Dynamically reports loaded model IDs
- `GET /health` — Server health check

---

## Rust Crate Workspace

v1.3.0's monolithic `src/` tree is replaced by 11 focused crates:

- `air-core`: `ArchSpec` primitives, GGUF + SafeTensors loaders, BPE/SentencePiece/Tiktoken, forward engine
- `air-hal`: CUDA (PTX JIT, `CudaMemoryPool`, streams, CUDA Graphs), ROCm, Metal, wgpu, CPU, attention
- `air-uqe`: 6 quantization families (F1 affine, F2 codebook, F3 FP microscale, F4 outlier, F5 sub-bit, F6 sparse)
- `air-ice`: Hybrid-aware `PagedKvCache` (`blocks_for_layer`), multi-tenant `RadixCacheTree`, KIVI, sinks, spill DMA
- `air-mie`: Vision, video, Hann+FFT Mel spectrogram audio, chunked prefill
- `air-engine`: `ExecutionEngine`, `DecodeExecutor`, `MultiLoraPool`, `Sampler`, `FsmGrammarEngine`, 7 speculative drafters
- `air-server`, `air-cli`, `air-ffi`, `air-python`, `air-bench`

