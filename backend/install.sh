#!/usr/bin/env bash
# Linux: PyBullet has manylinux wheels on PyPI — use pip with --only-binary.
# macOS: PyPI publishes no PyBullet wheels for Darwin — use conda (environment.yml) or Docker.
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

if [[ "$OS" == "Darwin" ]]; then
  echo "On macOS, PyPI does not ship PyBullet binary wheels (only Linux). pip cannot install"
  echo "PyBullet without compiling C++, which often fails. Use one of these instead:"
  echo ""
  echo "  1) Conda (recommended):"
  echo "       conda env create -f \"$SCRIPT_DIR/environment.yml\""
  echo "       conda activate autorl"
  echo "       cd \"$SCRIPT_DIR\" && uvicorn main:app --reload --host 127.0.0.1 --port 8000"
  echo ""
  echo "  2) If you already use Conda and have an env activated, install PyBullet then pip deps:"
  echo "       conda install -y -c conda-forge pybullet"
  echo "       $PYTHON -m pip install --upgrade pip"
  echo "       $PYTHON -m pip install -r requirements-no-pybullet.txt"
  echo ""
  echo "  3) Docker (from repo root):"
  echo "       docker build -f backend/Dockerfile -t autorl ."
  echo "       docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY=... autorl"
  exit 1
fi

if [[ "$MAJOR" -eq 3 ]] && [[ "$MINOR" -ge 13 ]]; then
  echo "ERROR: You are on Python ${MAJOR}.${MINOR}. PyBullet on PyPI has no manylinux wheel for 3.13+ yet,"
  echo "so pip compiles from source or finds no binary. Use Python 3.12, or use Docker."
  exit 1
fi

echo "Using: $($PYTHON --version)"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install --only-binary=pybullet -r requirements.txt
echo "OK: dependencies installed."
