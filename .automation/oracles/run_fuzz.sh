#!/usr/bin/env bash
# G5 Safety fuzz & sanitizer runner for Air.rs (16.md §5.6).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIRE_ASAN=0

for arg in "$@"; do
    case "$arg" in
        --require-asan)
            REQUIRE_ASAN=1
            ;;
        -h|--help)
            echo "Usage: $0 [--require-asan]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

cd "$REPO_ROOT"

echo "[G5] Running deterministic 10,000-iteration fuzz safety harness..."
cargo test -p air-core --test fuzz_safety -- --nocapture

HOST_TARGET="$(rustc -vV | awk '/^host:/ {print $2}')"
IS_NIGHTLY=0
if rustc --version | grep -q 'nightly'; then
    IS_NIGHTLY=1
fi

if [[ "$IS_NIGHTLY" -eq 1 && "${ASAN_ENABLE:-1}" != "0" ]]; then
    echo "[G5] Nightly rustc detected; running AddressSanitizer pass on $HOST_TARGET..."
    RUSTFLAGS="-Z sanitizer=address" \
    ASAN_OPTIONS="detect_leaks=0:abort_on_error=1" \
        cargo test --target "$HOST_TARGET" -p air-core --test fuzz_safety -- --nocapture
elif [[ "$REQUIRE_ASAN" -eq 1 ]]; then
    echo "[G5] ERROR: --require-asan set, but active rustc is not nightly." >&2
    exit 1
else
    echo "[G5] Active rustc is not nightly; skipping optional -Z sanitizer=address pass."
fi

echo "[G5] Safety fuzz suite passed."
