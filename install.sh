#!/usr/bin/env sh
# HormigaAI one-command installer for macOS, Linux and Android/Termux.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/dunkelness/hormigaai/main/install.sh | sh
# Or, after downloading this file:
#   sh install.sh
set -eu

REPO_URL="https://github.com/dunkelness/hormigaai.git"
TARGET_DIR="${HORMIGA_DIR:-hormigaai}"

say() { printf '%s\n' "$*"; }

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    say "Missing required command: $1"
    case "$(uname -s 2>/dev/null || echo unknown)" in
      Darwin) say "Install it with: xcode-select --install  # git/python3, or brew install $1" ;;
      Linux) say "Install it with your package manager, for example: sudo apt install $1" ;;
      *) say "Install $1 and run this script again." ;;
    esac
    exit 1
  fi
}

need_cmd git
if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  say "Missing Python 3. Install Python 3.10+ and run again."
  exit 1
fi

if [ -d "$TARGET_DIR/.git" ]; then
  say "Updating HormigaAI in $TARGET_DIR"
  git -C "$TARGET_DIR" pull --ff-only
elif [ -e "$TARGET_DIR" ]; then
  say "$TARGET_DIR already exists and is not a git checkout."
  say "Set HORMIGA_DIR to another folder, for example: HORMIGA_DIR=hormigaai2 sh install.sh"
  exit 1
else
  say "Cloning HormigaAI into $TARGET_DIR"
  git clone "$REPO_URL" "$TARGET_DIR"
fi

cd "$TARGET_DIR"
say "Starting HormigaAI..."
exec "$PYTHON" hormiga.py "$@"
