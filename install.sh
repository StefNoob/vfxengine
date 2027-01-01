#!/usr/bin/env sh
# vfxengine installer for macOS and Linux
# Usage: curl -fsSL https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.sh | sh
set -eu

REPO="${VFXENGINE_REPO:-StefNoob/vfxengine}"
INSTALL_DIR="${VFXENGINE_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${VFXENGINE_VERSION:-}"
BASE_URL="${VFXENGINE_BASE_URL:-}"

has() { command -v "$1" >/dev/null 2>&1; }

if ! has curl && ! has wget; then
    echo "Error: either curl or wget is required to download vfxengine." >&2
    exit 1
fi

dl() {
    if has curl; then
        curl -fsSL --retry 3 --connect-timeout 20 --max-time 300 "$1" -o "$2"
    else
        wget -q -T 60 -t 3 -O "$2" "$1"
    fi
}

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"
case "$OS_RAW" in
    Darwin)
        case "$ARCH_RAW" in
            arm64|aarch64) TRIPLE="aarch64-apple-darwin" ;;
            x86_64|amd64)  TRIPLE="x86_64-apple-darwin" ;;
            *) echo "Unsupported macOS architecture: $ARCH_RAW" >&2; exit 1 ;;
        esac
        ;;
    Linux)
        case "$ARCH_RAW" in
            x86_64|amd64) TRIPLE="x86_64-unknown-linux-gnu" ;;
            aarch64|arm64)
                echo "No prebuilt Linux ARM64 binary yet. Install from source with:" >&2
                echo "  cargo install --git https://github.com/$REPO" >&2
                exit 1
                ;;
            *) echo "Unsupported Linux architecture: $ARCH_RAW" >&2; exit 1 ;;
        esac
        ;;
    MINGW*|MSYS*|CYGWIN*)
        echo "Detected Windows ($OS_RAW). Run the PowerShell installer instead:" >&2
        echo '  powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 | iex"' >&2
        exit 1
        ;;
    *)
        echo "Unsupported OS: $OS_RAW (on Windows use install.ps1)" >&2
        exit 1
        ;;
esac

if [ -z "$VERSION" ]; then
    if has curl; then
        EFF_URL="$(curl -fsSL --connect-timeout 15 --max-time 30 -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" || true)"
        case "$EFF_URL" in
            */tag/*) VERSION="${EFF_URL##*/tag/}" ;;
        esac
    fi
    if [ -z "$VERSION" ]; then
        TMP_API="$(mktemp)"
        dl "https://api.github.com/repos/$REPO/releases/latest" "$TMP_API" || true
        VERSION="$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$TMP_API" | head -n 1)"
        rm -f "$TMP_API"
    fi
fi
if [ -z "$VERSION" ]; then
    echo "Error: could not determine latest vfxengine release version. Set VFXENGINE_VERSION=v0.4.0 and retry." >&2
    exit 1
fi
case "$VERSION" in v*) ;; *) VERSION="v$VERSION" ;; esac

ASSET="vfxengine-$TRIPLE.tar.gz"
if [ -z "$BASE_URL" ]; then
    BASE_URL="https://github.com/$REPO/releases/download/$VERSION"
fi
BASE_URL="$(echo "$BASE_URL" | sed 's:/*$::')"

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM

echo "[vfxengine] Downloading $ASSET ($VERSION)..."
dl "$BASE_URL/$ASSET" "$TMP_DIR/$ASSET"

if [ "${VFXENGINE_SKIP_CHECKSUM:-0}" != "1" ]; then
    dl "$BASE_URL/SHA256SUMS" "$TMP_DIR/SHA256SUMS"
    EXPECTED="$(awk -v a="$ASSET" '{f=$2; sub(/^\*/, "", f); if (f == a) {print $1; exit}}' "$TMP_DIR/SHA256SUMS")"
    if [ -z "$EXPECTED" ]; then
        echo "Error: SHA256SUMS has no entry for $ASSET" >&2
        exit 1
    fi
    if has sha256sum; then
        ACTUAL="$(sha256sum "$TMP_DIR/$ASSET" | awk '{print $1}')"
    elif has shasum; then
        ACTUAL="$(shasum -a 256 "$TMP_DIR/$ASSET" | awk '{print $1}')"
    else
        ACTUAL="$(openssl dgst -sha256 "$TMP_DIR/$ASSET" | awk '{print $NF}')"
    fi
    if [ "$EXPECTED" != "$ACTUAL" ]; then
        echo "Error: SHA-256 checksum mismatch for $ASSET (expected $EXPECTED, got $ACTUAL). Aborting." >&2
        exit 1
    fi
    echo "[vfxengine] SHA-256 checksum verified."
fi

mkdir -p "$TMP_DIR/extract"
tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR/extract"
BIN_PATH="$(find "$TMP_DIR/extract" -type f -name vfxengine | head -n 1)"
if [ -z "$BIN_PATH" ]; then
    echo "Error: vfxengine binary not found inside $ASSET" >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
DEST="$INSTALL_DIR/vfxengine"
cp "$BIN_PATH" "$DEST"
chmod 755 "$DEST"
if [ "$OS_RAW" = "Darwin" ] && has xattr; then
    xattr -d com.apple.quarantine "$DEST" 2>/dev/null || true
fi

echo "[vfxengine] Installed $("$DEST" --version) to $DEST"

case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        if [ "${VFXENGINE_NO_PATH_UPDATE:-0}" != "1" ]; then
            LINE="export PATH=\"$INSTALL_DIR:\$PATH\""
            SHELL_NAME="$(basename "${SHELL:-/bin/sh}")"
            RC=""
            case "$SHELL_NAME" in
                zsh) RC="$HOME/.zshrc" ;;
                bash) RC="$HOME/.bashrc" ;;
            esac
            if [ -n "$RC" ]; then
                touch "$RC"
                if ! grep -Fq "$INSTALL_DIR" "$RC"; then
                    printf '\n# Added by vfxengine installer\n%s\n' "$LINE" >> "$RC"
                    echo "[vfxengine] Added $INSTALL_DIR to PATH in $RC (open a new terminal or run: $LINE)"
                fi
            else
                echo "[vfxengine] Add $INSTALL_DIR to your PATH: $LINE"
            fi
        fi
        ;;
esac

echo ""
echo "Get started:"
echo "  vfxengine doctor"
echo "  vfxengine preview --open"
echo "  vfxengine quick campfire_loop"
echo ""
echo "AI Agents (MCP):"
echo "  vfxengine mcp-config"
echo "  vfxengine mcp-config --npx"