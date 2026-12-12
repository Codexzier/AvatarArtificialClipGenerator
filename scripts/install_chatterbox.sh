#!/usr/bin/env bash
# Installiert Chatterbox Multilingual (Resemble AI, MIT) in eine eigene Umgebung .venv-chatterbox.
# Eigene Umgebung, weil Chatterbox feste Versionen verlangt (torch 2.6.0, numpy 1.x), die nicht zur App passen.
# Download: PyTorch mit CUDA und Abhängigkeiten, grob 3-4 GB. Die Modelle lädt danach scripts/download_chatterbox.sh.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PY="${PYTHON:-python3.12}"
command -v "$PY" >/dev/null || { echo "$PY fehlt (Chatterbox braucht Python 3.10-3.13)."; exit 1; }
[ -d .venv-chatterbox ] || "$PY" -m venv .venv-chatterbox
.venv-chatterbox/bin/python -m pip install --upgrade pip
.venv-chatterbox/bin/python -m pip install "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git"
.venv-chatterbox/bin/python -c "import torch, chatterbox.mtl_tts; print('torch', torch.__version__, '| CUDA verfügbar:', torch.cuda.is_available())"
echo "Weiter mit: scripts/download_chatterbox.sh"
