#!/usr/bin/env bash
# Air.rs v2.1.0 — Unified OS & Hardware Agnostic One-Line Installer / Uninstaller
set -euo pipefail

REPO="SunayHegde2006/Air.rs"
DEFAULT_INSTALL_DIR="$HOME/.local/bin"
INSTALL_DIR="${AIR_INSTALL_DIR:-$DEFAULT_INSTALL_DIR}"
VERSION="${AIR_VERSION:-latest}"
FALLBACK_VERSION="2.1.0"

if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
else
    RED=''; GREEN=''; YELLOW=''; NC=''
fi

info()  { echo -e "${GREEN}[air]${NC} $*"; }
warn()  { echo -e "${YELLOW}[air]${NC} $*"; }

DO_UNINSTALL=0
KEEP_DATA=0
for arg in "$@"; do
    case "$arg" in
        --uninstall|-u|uninstall) DO_UNINSTALL=1 ;;
        --keep-data) KEEP_DATA=1 ;;
    esac
done

if [ "$DO_UNINSTALL" -eq 1 ]; then
    info "Uninstalling Air.rs..."
    rm -f "${INSTALL_DIR}/air-rs" "${INSTALL_DIR}/air"
    if [ "$KEEP_DATA" -eq 0 ]; then
        rm -rf "${HOME}/.air-rs"
        info "✓ Air.rs uninstalled from ${INSTALL_DIR} and ${HOME}/.air-rs"
    else
        info "✓ Air.rs binary removed from ${INSTALL_DIR} (kept ${HOME}/.air-rs)"
    fi
    exit 0
fi

fetch_stdout() {
    local url="$1"
    if command -v curl &>/dev/null; then
        curl -fsSL "$url" 2>/dev/null
    elif command -v wget &>/dev/null; then
        wget -qO- "$url" 2>/dev/null
    else
        return 1
    fi
}

fetch_file() {
    local url="$1" dest="$2"
    if command -v curl &>/dev/null; then
        curl -fsSL "$url" -o "$dest" 2>/dev/null
    elif command -v wget &>/dev/null; then
        wget -qO "$dest" "$url" 2>/dev/null
    else
        return 1
    fi
}

detect_os() {
    local os
    os="$(uname -s 2>/dev/null || echo "unknown")"
    case "$os" in
        Linux*)             echo "linux" ;;
        Darwin*)            echo "macos" ;;
        CYGWIN*|MINGW*|MSYS*) echo "windows" ;;
        FreeBSD*|OpenBSD*|NetBSD*) echo "bsd" ;;
        *)                  echo "unknown" ;;
    esac
}

detect_arch() {
    local arch
    arch="$(uname -m 2>/dev/null || uname -p 2>/dev/null || echo "unknown")"
    case "$arch" in
        x86_64|amd64)         echo "x86_64" ;;
        aarch64|arm64|armv8*) echo "aarch64" ;;
        armv7*|arm)           echo "armv7" ;;
        riscv64)              echo "riscv64" ;;
        *)                    echo "$arch" ;;
    esac
}

OS="$(detect_os)"
ARCH="$(detect_arch)"

info "Air.rs v${FALLBACK_VERSION} Installer — Detecting environment..."
info "  OS: ${OS} ($(uname -s 2>/dev/null || echo 'unknown'))"
info "  Hardware Arch: ${ARCH}"

if command -v nvidia-smi &>/dev/null; then
    info "  Hardware Acceleration: NVIDIA CUDA GPU detected"
elif [ "$OS" = "macos" ]; then
    info "  Hardware Acceleration: Apple Silicon Metal / Accelerate detected"
elif command -v vulkaninfo &>/dev/null; then
    info "  Hardware Acceleration: Vulkan API detected"
else
    info "  Hardware Acceleration: CPU SIMD (AVX-512F / AVX2 / NEON) fallback"
fi

BINARY="air-rs-${OS}-${ARCH}"
if [ "$OS" = "windows" ]; then
    BINARY="${BINARY}.exe"
fi

INSTALLED=0

if command -v curl &>/dev/null || command -v wget &>/dev/null; then
    if [ "$VERSION" = "latest" ]; then
        TAG="$(fetch_stdout "https://api.github.com/repos/${REPO}/releases/latest" \
            | grep '"tag_name"' | head -n 1 | sed -E 's/.*"v?([^"]+)".*/\1/' || true)"
        RESOLVED_VERSION="${TAG:-$FALLBACK_VERSION}"
    else
        RESOLVED_VERSION="${VERSION#v}"
    fi

    info "Fetching Air.rs v${RESOLVED_VERSION}..."
    DOWNLOAD_URL="https://github.com/${REPO}/releases/download/v${RESOLVED_VERSION}/${BINARY}.tar.gz"
    TEMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t 'air_install')"
    clean_temp() { rm -rf "$TEMP_DIR"; }
    trap clean_temp EXIT

    if fetch_file "$DOWNLOAD_URL" "${TEMP_DIR}/air-rs.tar.gz"; then
        if tar -tzf "${TEMP_DIR}/air-rs.tar.gz" &>/dev/null; then
            tar -xzf "${TEMP_DIR}/air-rs.tar.gz" -C "$TEMP_DIR"
            if [ -f "${TEMP_DIR}/air-rs" ] || [ -f "${TEMP_DIR}/air-rs.exe" ]; then
                mkdir -p "$INSTALL_DIR"
                cp "${TEMP_DIR}/air-rs"* "${INSTALL_DIR}/"
                chmod +x "${INSTALL_DIR}/air-rs"* 2>/dev/null || true
                INSTALLED=1
                info "✓ Successfully installed pre-built binary to ${INSTALL_DIR}"
            fi
        fi
    fi
fi

if [ "$INSTALLED" -eq 0 ] && command -v cargo &>/dev/null; then
    info "Pre-built binary unavailable for ${OS}/${ARCH}. Compiling air-cli from source using Cargo..."
    if [ -f "Cargo.toml" ]; then
        cargo build --release -p air-cli
        if [ -f "target/release/air-rs" ]; then
            mkdir -p "$INSTALL_DIR"
            cp target/release/air-rs "${INSTALL_DIR}/air-rs"
            chmod +x "${INSTALL_DIR}/air-rs"
            INSTALLED=1
            info "✓ Successfully built from source with Cargo!"
        fi
    else
        info "Installing via cargo install from repository..."
        cargo install --git "https://github.com/${REPO}.git" air-cli --root "$(dirname "$INSTALL_DIR")" && INSTALLED=1 || true
    fi
fi

if [ "$INSTALLED" -eq 0 ] && [ -f "target/release/air-rs" ]; then
    mkdir -p "$INSTALL_DIR"
    cp target/release/air-rs "${INSTALL_DIR}/air-rs"
    chmod +x "${INSTALL_DIR}/air-rs"
    INSTALLED=1
    info "✓ Copied local release build to ${INSTALL_DIR}"
fi

if [ "$INSTALLED" -eq 0 ]; then
    warn "Could not download pre-built binary or compile via Cargo automatically."
    warn "Install Rust: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
    warn "Then run: cargo build --release -p air-cli"
    exit 1
fi

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        SHELL_NAME="$(basename "${SHELL:-bash}")"
        case "$SHELL_NAME" in
            zsh)  SHELL_RC="$HOME/.zshrc" ;;
            fish) SHELL_RC="$HOME/.config/fish/config.fish" ;;
            bash) SHELL_RC="$HOME/.bashrc" ;;
            *)    SHELL_RC="$HOME/.profile" ;;
        esac
        if [ -d "$(dirname "$SHELL_RC")" ]; then
            if ! [ -f "$SHELL_RC" ] || ! grep -Fq "$INSTALL_DIR" "$SHELL_RC"; then
                if [ "$SHELL_NAME" = "fish" ]; then
                    echo "fish_add_path $INSTALL_DIR" >> "$SHELL_RC"
                else
                    echo "export PATH=\"$INSTALL_DIR:\$PATH\"" >> "$SHELL_RC"
                fi
                info "Added ${INSTALL_DIR} to ${SHELL_RC}"
                warn "Run 'source ${SHELL_RC}' or open a new terminal session to update PATH."
            fi
        fi
        ;;
esac

info "✓ Air.rs installation complete!"
info "  Binary location: ${INSTALL_DIR}/air-rs"
info "  Launch 10-view TUI: air-rs"
info "  Zero-config HF Download (+ [t] HF_TOKEN): press [9] inside TUI"
info "  Hardware placement override: press [0] inside TUI or run: air-rs plan <model>"
info "  Zero-copy mmap GGUF (incl. 3D MoE) + prefill_v3 + 15/15 GPU Q4 + .uqe.json server"
info "  Strata-style Tune sweep: air-rs tune"
info "  Headless CLI help: air-rs --no-tui --help"
