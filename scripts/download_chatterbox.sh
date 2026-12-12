#!/usr/bin/env bash
# Zeigt die Chatterbox-Modelldateien mit Größe; mit --yes werden sie nach models/chatterbox geladen.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
exec .venv-chatterbox/bin/python -I app/tts/chatterbox_worker.py --download models/chatterbox "$@"
