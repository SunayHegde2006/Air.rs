#!/usr/bin/env bash
set -euo pipefail

echo "=== Air.rs v2.1.0 Monorepo Verification ==="
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

echo "=== Python API & 5 Ecosystem Integrations ==="
python3 -m unittest discover -s crates/air-python/tests -p "test_*.py"
for d in integrations/*/; do
  echo "--- Testing $d ---"
  python3 -m unittest discover -s "${d}tests" -p "test_*.py"
done

echo "=== Oracles (G2 & Agent Loop) ==="
python3 .automation/oracles/g2_verify.py
python3 .automation/agent_loop.py --self-check
echo "MONOREPO_VERIFY_OK"

