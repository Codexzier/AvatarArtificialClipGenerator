#!/usr/bin/env bash
# Aktualisiert ComfyUI (neuer Code + Python-Pakete in der eigenen venv ComfyUI/.venv) und startet den Dienst neu.
# Nie das System-pip verwenden: Pop!_OS/Ubuntu sperrt es ("externally-managed-environment").
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x ComfyUI/.venv/bin/pip ] || { echo "ComfyUI/.venv fehlt. Zuerst scripts/install_comfyui.sh ausführen."; exit 1; }
cd ComfyUI
echo "== Code aktualisieren"
git pull --ff-only
echo "== Python-Pakete in ComfyUI/.venv aktualisieren"
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt
if [ -f custom_nodes/ComfyUI-GGUF/requirements.txt ]; then
  .venv/bin/pip install -r custom_nodes/ComfyUI-GGUF/requirements.txt
fi
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '| CUDA verfügbar:', torch.cuda.is_available())"
if grep -q "WanInfiniteTalkToVideo" comfy_extras/nodes_wan.py; then
  echo "InfiniteTalk (Komödie, gemeinsames Bild): vorhanden"
else
  echo "WARNUNG: InfiniteTalk fehlt auch nach dem Update."
fi
if systemctl --user is-active --quiet avatargen-comfyui.service; then
  echo "== ComfyUI-Dienst neu starten"
  systemctl --user restart avatargen-comfyui.service
  echo "fertig (Dienst läuft: $(systemctl --user is-active avatargen-comfyui.service))"
else
  echo "fertig. ComfyUI läuft nicht als Dienst: bitte scripts/start_comfyui.sh neu starten."
fi
