#!/bin/sh
# Installs the latest release of conversation-stenography on Linux or macOS:
#
#   curl -fsSL https://raw.githubusercontent.com/nethical6/conversation-steganography/main/install.sh | sh
#
# It goes to ~/.local/bin, or to CONVERSATION_STENOGRAPHY_INSTALL_DIR if set.
set -eu

name="conversation-stenography"
base="${CONVERSATION_STENOGRAPHY_DOWNLOAD_URL:-https://github.com/nethical6/conversation-steganography/releases/latest/download}"
dir="${CONVERSATION_STENOGRAPHY_INSTALL_DIR:-$HOME/.local/bin}"

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=darwin ;;
  *)
    echo "This installer is for Linux and macOS. On Windows, run in PowerShell:" >&2
    echo "  irm https://raw.githubusercontent.com/nethical6/conversation-steganography/main/install.ps1 | iex" >&2
    exit 1
    ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=amd64 ;;
  arm64 | aarch64) arch=arm64 ;;
  *)
    echo "There is no release for $(uname -m) processors; build from source instead." >&2
    exit 1
    ;;
esac

asset="${name}_${os}_${arch}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $asset..."
curl -fsSL "$base/$asset" -o "$tmp/$name"
curl -fsSL "$base/checksums.txt" -o "$tmp/checksums.txt"

expected="$(awk -v file="$asset" '$2 == file { print $1 }' "$tmp/checksums.txt")"
if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$tmp/$name" | awk '{ print $1 }')"
else
  actual="$(shasum -a 256 "$tmp/$name" | awk '{ print $1 }')"
fi
if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
  echo "The download does not match its checksum, so it was not installed." >&2
  exit 1
fi

mkdir -p "$dir"
chmod +x "$tmp/$name"
mv "$tmp/$name" "$dir/$name"
echo "Installed $dir/$name"

case ":$PATH:" in
  *":$dir:"*) ;;
  *)
    case "${SHELL:-}" in
      */zsh) profile="$HOME/.zshrc" ;;
      */bash) profile="$HOME/.bashrc" ;;
      *) profile="$HOME/.profile" ;;
    esac
    echo
    echo "$dir is not on your PATH yet. Add it with:"
    echo "  echo 'export PATH=\"$dir:\$PATH\"' >> $profile"
    echo "then open a new terminal."
    ;;
esac
echo
echo "Next, run: $name setup"
