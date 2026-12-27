#!/usr/bin/env bash
# Idempotent Ubuntu cloud/bootstrap setup for ActinTrackCV.
# Installs the same Qt/FFmpeg system packages and Python 3.12 venv used by
# .github/workflows/validation.yml. Does not run tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  echo "OS: ${PRETTY_NAME:-unknown}"
  if [[ "${ID:-}" != "ubuntu" ]]; then
    echo "This bootstrap targets Ubuntu 24.04." >&2
    exit 1
  fi
  if [[ "${VERSION_ID:-}" != "24.04" ]]; then
    echo "WARN: expected Ubuntu 24.04; continuing on ${VERSION_ID:-unknown}."
  fi
else
  echo "WARN: /etc/os-release not found; continuing without an OS check."
fi

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3-pip \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libxkbcommon-x11-0 \
    libxcb-cursor0 \
    libdbus-1-3 \
    ffmpeg
else
  echo "apt-get is required to install Qt/FFmpeg and Python 3.12 packages." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.12 is required." >&2
  exit 1
fi

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$ROOT/.venv"
fi

"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"

echo "Python: $("$ROOT/.venv/bin/python" --version)"
echo "Virtualenv: $ROOT/.venv"

# R 4.4 and jsonlite gates stay on GitHub Actions unless R is already present.
if command -v Rscript >/dev/null 2>&1; then
  echo "R: $(Rscript --version 2>&1)"
  Rscript -e 'if (!requireNamespace("jsonlite", quietly = TRUE)) install.packages("jsonlite", repos = "https://cloud.r-project.org")'
  Rscript -e 'cat("jsonlite:", as.character(packageVersion("jsonlite")), "\n")'
else
  echo "Rscript not found. R 4.4 / jsonlite Shiny gates remain GitHub Actions-only."
fi

echo "Bootstrap complete. Tests were not run."
