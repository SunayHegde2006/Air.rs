#!/usr/bin/env bash
# G3 Perplexity quality & long-context state-drift oracle (16.md §5.4).
set -euo pipefail

LLAMA_CPP_TAG="${LLAMA_CPP_TAG:-b4200}"
MAX_PPL_DIFF="${MAX_PPL_DIFF:-0.05}"
MAX_DRIFT="${MAX_DRIFT:-0.10}"
CTX_LEN="${CTX_LEN:-512}"
CHUNKS="${CHUNKS:-40}"

MODEL="${MODEL_PATH:-model.gguf}"
DATASET="${DATASET_PATH:-wiki.test.raw}"
DATASET_SHA256="${DATASET_SHA256:-dataset.sha256}"
REF_BIN="${LLAMA_PERPLEXITY_BIN:-llama-perplexity}"
AIR_BIN="${AIR_RS_BIN:-./target/release/air-rs}"
RUN_LONG_CTX=1

usage() {
    cat <<EOF
Usage: $0 [options]
  --model PATH       GGUF model file (default: model.gguf)
  --dataset PATH     wikitext-2-raw-v1 test file (default: wiki.test.raw)
  --sha256 PATH      sha256sum manifest for dataset (default: dataset.sha256)
  --ref-bin PATH     llama.cpp llama-perplexity binary at tag ${LLAMA_CPP_TAG}
  --air-bin PATH     air-rs binary (default: ./target/release/air-rs)
  --skip-long-ctx    skip 8192/32768 hybrid state drift checks
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --sha256) DATASET_SHA256="$2"; shift 2 ;;
        --ref-bin) REF_BIN="$2"; shift 2 ;;
        --air-bin) AIR_BIN="$2"; shift 2 ;;
        --skip-long-ctx) RUN_LONG_CTX=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! -f "$DATASET_SHA256" ]]; then
    echo "G3 ERROR: missing dataset checksum manifest '$DATASET_SHA256' (fail closed)" >&2
    exit 1
fi
if [[ ! -f "$DATASET" ]]; then
    echo "G3 ERROR: missing dataset '$DATASET' (fail closed)" >&2
    exit 1
fi
if [[ ! -f "$MODEL" ]]; then
    echo "G3 ERROR: missing model '$MODEL' (fail closed)" >&2
    exit 1
fi

echo "[G3] Verifying wikitext-2-raw-v1 checksum ($DATASET_SHA256)..."
sha256sum -c "$DATASET_SHA256"

if ! command -v "$REF_BIN" >/dev/null 2>&1 && [[ ! -x "$REF_BIN" ]]; then
    echo "G3 ERROR: reference binary '$REF_BIN' (llama.cpp ${LLAMA_CPP_TAG}) not found" >&2
    exit 1
fi
if ! command -v "$AIR_BIN" >/dev/null 2>&1 && [[ ! -x "$AIR_BIN" ]]; then
    echo "G3 ERROR: air-rs binary '$AIR_BIN' not found" >&2
    exit 1
fi

if "$REF_BIN" --version 2>&1 | grep -Eq 'b[0-9]+' && ! "$REF_BIN" --version 2>&1 | grep -q "$LLAMA_CPP_TAG"; then
    echo "G3 WARN: reference binary version does not match pinned tag ${LLAMA_CPP_TAG}" >&2
fi

extract_ppl() {
    python3 -c '
import math, re, sys
text = sys.stdin.read()
patterns = [
    r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)",
    r"(?:perplexity|PPL)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
]
for pat in patterns:
    m = re.findall(pat, text, flags=re.IGNORECASE)
    if m:
        val = float(m[-1])
        if math.isfinite(val) and val > 0.0:
            print(f"{val:.6f}")
            sys.exit(0)
sys.exit(1)
'
}

assert_within_tol() {
    local ours="$1"
    local ref="$2"
    local tol="$3"
    local label="$4"
    python3 - "$ours" "$ref" "$tol" "$label" <<'PY'
import math, sys
ours, ref, tol = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
label = sys.argv[4]
diff = abs(ours - ref)
if not (math.isfinite(diff) and diff < tol):
    print(f"[FAIL] {label}: ours={ours:.6f} ref={ref:.6f} |diff|={diff:.6f} >= {tol}", file=sys.stderr)
    sys.exit(1)
print(f"[PASS] {label}: ours={ours:.6f} ref={ref:.6f} |diff|={diff:.6f} < {tol}")
PY
}

echo "[G3] Running reference perplexity (${REF_BIN}, tag=${LLAMA_CPP_TAG}, ctx=${CTX_LEN}, chunks=${CHUNKS})..."
REF_OUT="$("$REF_BIN" -m "$MODEL" -f "$DATASET" -c "$CTX_LEN" --chunks "$CHUNKS" 2>&1)"
REF_PPL="$(printf '%s\n' "$REF_OUT" | extract_ppl)" || {
    echo "G3 ERROR: failed to parse reference PPL from output:" >&2
    printf '%s\n' "$REF_OUT" >&2
    exit 1
}

echo "[G3] Running Air.rs perplexity (${AIR_BIN}, ctx=${CTX_LEN}, chunks=${CHUNKS})..."
OURS_OUT="$("$AIR_BIN" perplexity "$MODEL" -f "$DATASET" -c "$CTX_LEN" --chunks "$CHUNKS" 2>&1)"
OURS_PPL="$(printf '%s\n' "$OURS_OUT" | extract_ppl)" || {
    echo "G3 ERROR: failed to parse Air.rs PPL from output:" >&2
    printf '%s\n' "$OURS_OUT" >&2
    exit 1
}

assert_within_tol "$OURS_PPL" "$REF_PPL" "$MAX_PPL_DIFF" "G3 perplexity ctx=${CTX_LEN}"

if [[ "$RUN_LONG_CTX" -eq 1 ]]; then
    # Long-context hybrid state drift gate (gated_deltanet, mamba2, lightning_attn, mla)
    for ctx in 8192 32768; do
        echo "[G3] Running long-context hybrid state drift check at ctx=${ctx}..."
        LONG_REF_OUT="$("$REF_BIN" -m "$MODEL" -f "$DATASET" -c "$ctx" --chunks "$CHUNKS" 2>&1)"
        LONG_REF_PPL="$(printf '%s\n' "$LONG_REF_OUT" | extract_ppl)"
        LONG_OURS_OUT="$("$AIR_BIN" perplexity "$MODEL" -f "$DATASET" -c "$ctx" --chunks "$CHUNKS" 2>&1)"
        LONG_OURS_PPL="$(printf '%s\n' "$LONG_OURS_OUT" | extract_ppl)"
        assert_within_tol "$LONG_OURS_PPL" "$LONG_REF_PPL" "$MAX_DRIFT" "G3 hybrid state drift ctx=${ctx}"
    done
fi

echo "G3_PERPLEXITY_OK"
