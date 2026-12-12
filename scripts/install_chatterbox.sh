#!/usr/bin/env bash
# Installiert Chatterbox Multilingual (Resemble AI, MIT) in eine eigene Umgebung .venv-chatterbox.
# Eigene Umgebung, weil Chatterbox feste Versionen verlangt (torch 2.6.0, numpy 1.x), die nicht zur App passen.
# Download: PyTorch mit CUDA und Abhängigkeiten, grob 3-4 GB. Die Modelle lädt danach scripts/download_chatterbox.sh.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
# Bevorzugt das System-Python: portable Python-Builds (z. B. von StabilityMatrix) ließen numba/llvmlite abstürzen.
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -x /usr/bin/python3.12 ]; then PY=/usr/bin/python3.12
else PY=python3.12; fi
command -v "$PY" >/dev/null || { echo "$PY fehlt (Chatterbox braucht Python 3.10-3.13)."; exit 1; }
"$PY" -c "import ensurepip" 2>/dev/null || { echo "Für $PY fehlt venv: sudo apt install python3.12-venv"; exit 1; }
echo "Verwende Python: $(readlink -f "$(command -v "$PY")")"
[ -d .venv-chatterbox ] || "$PY" -m venv .venv-chatterbox
.venv-chatterbox/bin/python -m pip install --upgrade pip
.venv-chatterbox/bin/python -m pip install "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git"
# Bewährte numba/llvmlite-Versionen: numba 0.68 / llvmlite 0.50 stürzten beim Kompilieren (librosa) mit
# Speicherzugriffsfehler ab. 0.61.2/0.44.0 sind mit librosa 0.11 und numpy 1.26 verträglich.
.venv-chatterbox/bin/python -m pip install "numba==0.61.2" "llvmlite==0.44.0"
.venv-chatterbox/bin/python -X faulthandler -c "import torch; from librosa import resample; import chatterbox.mtl_tts; print('torch', torch.__version__, '| CUDA verfügbar:', torch.cuda.is_available())"
echo "Weiter mit: scripts/download_chatterbox.sh"
