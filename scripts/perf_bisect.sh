#!/usr/bin/env bash
# G4 git-bisect runner: exits 0 (good), 1 (regression/bad), 125 (skip untestable commit).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE="${PERF_BASELINE:-$REPO_ROOT/.automation/baselines/rtx3060.json}"
MAX_REGRESSION="${PERF_MAX_REGRESSION:-0.05}"
ORACLE="$REPO_ROOT/.automation/oracles/perf_gate.py"

if [[ ! -f "$BASELINE" || ! -f "$ORACLE" ]]; then
    echo "perf_bisect: missing baseline or oracle ($BASELINE, $ORACLE)" >&2
    exit 125
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/air_perf_bisect.XXXXXX")"
trap 'rm -rf "$WORKDIR"' EXIT
CURRENT_JSON="$WORKDIR/current.json"

cd "$REPO_ROOT"

if [[ -n "${AIR_BENCH_BIN:-}" ]]; then
    BENCH_BIN="$AIR_BENCH_BIN"
    if [[ "$BENCH_BIN" != /* ]]; then
        BENCH_BIN="$REPO_ROOT/$BENCH_BIN"
    fi
else
    if ! cargo build --release -p air-bench >&2; then
        echo "perf_bisect: build failed; skipping commit (125)" >&2
        exit 125
    fi
    BENCH_BIN="$REPO_ROOT/target/release/air-bench"
fi

if [[ ! -x "$BENCH_BIN" ]]; then
    echo "perf_bisect: air-bench binary not executable at $BENCH_BIN" >&2
    exit 125
fi

# Run inside isolated workdir so fallback kernel_profile.json does not dirty the tree.
if ! (cd "$WORKDIR" && "$BENCH_BIN" --ncu --json "$CURRENT_JSON" --peak-check); then
    echo "perf_bisect: air-bench failed" >&2
    exit 1
fi

if [[ ! -f "$CURRENT_JSON" && -f "$WORKDIR/kernel_profile.json" ]]; then
    cp "$WORKDIR/kernel_profile.json" "$CURRENT_JSON"
fi

if [[ ! -f "$CURRENT_JSON" ]]; then
    echo "perf_bisect: benchmark did not produce $CURRENT_JSON" >&2
    exit 125
fi

set +e
python3 "$ORACLE" \
    --current "$CURRENT_JSON" \
    --baseline "$BASELINE" \
    --max-regression "$MAX_REGRESSION"
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
    exit 0
elif [[ $rc -eq 1 ]]; then
    exit 1
else
    exit 125
fi
