set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    just --list

build:
    cargo build --release

dev *ARGS:
    cargo watch -x "run -- {{ARGS}}"

test:
    cargo test --workspace

test-gpu:
    cargo test -p air-hal -p air-bench -- --nocapture

calibrate-peaks:
    cargo run --release -p air-bench -- --calibrate-peaks

g1:
    cargo run --release -p air-bench -- --verify-v2-fails
    cargo run --release -p air-bench -- --peak-check --json kernel_profile.json

g2:
    python3 .automation/oracles/make_fixtures.py --verify
    python3 .automation/oracles/g2_verify.py

g5:
    bash .automation/oracles/run_fuzz.sh

verify: test g1 g2 g5
    python3 .automation/agent_loop.py --self-check
    cargo clippy --workspace --all-targets -- -D warnings

monorepo:
    bash scripts/verify_monorepo.sh

bench:
    cargo run --release -p air-bench -- --peak-check

tune *ARGS:
    cargo run --release -p air-cli -- tune {{ARGS}}

plan *ARGS:
    cargo run --release -p air-cli -- plan {{ARGS}}

placement-proof:
    cargo run --release -p air-engine --example placement_proof

test-mmap-gpu:
    cargo test -p air-engine --test engine_tests test_zero_copy_mmap_all_layers_and_cuda_q4_dispatch -- --nocapture
    cargo test -p air-engine --test engine_tests test_runtime_placement_policy_gdn_cache_and_live_expert_trace -- --nocapture

test-multimodal:
    cargo test -p air-mie -p air-core ops::diffusion

lint:
    cargo clippy --workspace --all-targets -- -D warnings
    cargo fmt --all -- --check

fmt:
    cargo fmt --all

kernels:
    python3 scripts/build_kernels.py

charts:
    python3 scripts/generate_readme_charts.py

clean:
    cargo clean
    rm -rf kernels/precompiled/*

install-local:
    cargo build --release -p air-cli
    cp target/release/air-rs ~/.local/bin/air-rs
