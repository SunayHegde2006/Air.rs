#!/usr/bin/env bash
# Air.rs v2.1.0 — Unified Uninstaller
set -euo pipefail

INSTALL_DIR="${AIR_INSTALL_DIR:-$HOME/.local/bin}"
KEEP_DATA=0
for arg in "$@"; do
    case "$arg" in
        --keep-data) KEEP_DATA=1 ;;
    esac
done

if [ -t 1 ]; then
    GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
else
    GREEN=''; YELLOW=''; NC=''
fi

echo -e "${GREEN}[air]${NC} Uninstalling Air.rs..."
rm -f "${INSTALL_DIR}/air-rs" "${INSTALL_DIR}/air"
if [ "$KEEP_DATA" -eq 0 ]; then
    rm -rf "${HOME}/.air-rs"
    echo -e "${GREEN}[air]${NC} ✓ Removed binary from ${INSTALL_DIR} and data (${HOME}/.air-rs: hub/, tuning.json, placement.json, hf_token)"
else
    echo -e "${GREEN}[air]${NC} ✓ Removed binary from ${INSTALL_DIR} (kept ${HOME}/.air-rs: hub/, tuning.json, placement.json, hf_token)"
fi

if [[ ":${PATH}:" == *":${INSTALL_DIR}:"* ]]; then
    echo -e "${YELLOW}[air]${NC} Note: ${INSTALL_DIR} is still in PATH (edit your shell rc only if no other tools use it)."
fi
