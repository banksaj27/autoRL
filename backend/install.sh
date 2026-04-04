#!/usr/bin/env bash
# Install backend deps without triggering a PyBullet source build (often fails on macOS with clang).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "ERROR: '$PYTHON' not found. Activate your venv or set PYTHON=/path/to/python3.12"
  exit 1
fi

MAJOR=$("$PYTHON" -c 'import sys; print(sys.version_info.major)')
MINOR=$("$PYTHON" -c 'import sys; print(sys.version_info.minor)')
OS=$(uname -s)

if [[ "$MAJOR" -eq 3 ]] && [[ "$MINOR" -ge 13 ]]; then
  echo "ERROR: You are on Python ${MAJOR}.${MINOR}. PyBullet often has no pip wheel for 3.13+ yet,"
  echo "so pip compiles from source and that frequently fails (clang exit code 1)."
  echo ""
  if [[ "$OS" == "Darwin" ]]; then
    echo "On macOS, use Python 3.12 in a fresh venv, then re-run this script:"
    echo "  brew install python@3.12"
    echo "  /opt/homebrew/opt/python@3.12/bin/python3.12 -m venv .venv"
    echo "  source .venv/bin/activate"
    echo "  ./install.sh"
  else
    echo "Use Python 3.12 (or 3.11), or run from Docker (see backend/Dockerfile in the repo root)."
  fi
  exit 1
fi

echo "Using: $($PYTHON --version)"
"$PYTHON" -m pip install --upgrade pip
# Only wheels for PyBullet — avoids long C++ builds that then fail.
"$PYTHON" -m pip install --only-binary=pybullet -r requirements.txt
echo "OK: dependencies installed."
