# Verification Gates for Air.rs v2.1.0 (16.md + v2.1.0 Roadmap)

- [x] G1: Physics gate & RTX 3060 calibration (`air-bench --verify-v2-fails` + `--peak-check`)
  CHECK: ./target/release/air-bench --verify-v2-fails && ./target/release/air-bench --peak-check --json kernel_profile.json
  EXPECT: G1_PEAK_CHECK_PASSED
  EVIDENCE: verified on NVIDIA GeForce RTX 3060 (calibrated memcpy=320.00 GB/s, HMMA=24.95 TFLOPS, L2=833.08 GB/s; jitter-resistant peak_time_kernel verified 3/3 back-to-back; prefill_v2 rejected at 50.0% MMA work; prefill_v3 passed)

- [x] G2: Golden numerics oracle across all 7 SafeTensors architectures
  CHECK: python3 .automation/oracles/make_fixtures.py --verify && python3 .automation/oracles/g2_verify.py
  EXPECT: G2 ALL 7 ARCHS PASSED
  EVIDENCE: verified llama, gemma2, gemma3, qwen3_next, deepseek_v2, mamba2, bert (max_abs <= 1.20e-05 < 2e-2)

- [x] G3: Perplexity & long-context harness + CLI `perplexity` command
  CHECK: bash -n .automation/oracles/g3_perplexity.sh && ./target/release/air-rs perplexity tests/fixtures/llama --file README.md --chunks 2
  EXPECT: Perplexity (
  EVIDENCE: script syntax checked and live CLI perplexity verified on tests/fixtures/llama; full llama.cpp b4200 + wikitext-2 comparison requires external binary/dataset

- [x] G4: Performance regression gate & bisect script
  CHECK: python3 .automation/oracles/perf_gate.py --current kernel_profile.json --baseline .automation/baselines/rtx3060.json --require-calibrated
  EXPECT: PERF GATE PASSED
  EVIDENCE: verified 13 real RTX 3060 kernels within +/-5% against calibrated baseline

- [x] G5: Safety fuzz harness (10,000 cases across 6 generators + ASAN)
  CHECK: bash .automation/oracles/run_fuzz.sh
  EXPECT: FUZZ_10000_OK
  EVIDENCE: standard and -Z sanitizer=address passes completed 10,000 iterations with 0 panics

- [x] G6: Workspace tests, zero-warning Clippy, C/C++ ABI & Python extension smoke
  CHECK: cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
  EXPECT: test result: ok.
  EVIDENCE: all 11 crates compiled with 0 warnings (169/169 Rust tests across 28 suites), air-python 3/3, 5 integrations 15/15, C11/C++17 ABI smoke, and live _air_rs.abi3.so Python import

- [x] G7: Governance, supply chain & autonomous loop self-check
  CHECK: python3 .automation/agent_loop.py --self-check
  EXPECT: AGENT_LOOP_OK
  EVIDENCE: CODEOWNERS, policy.yaml, deny.toml, 8 workflows, and 5 integration packages verified
