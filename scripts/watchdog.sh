#!/usr/bin/env bash
# Wächter: prüft App und ComfyUI und startet hängende Dienste neu (systemd-Timer, jede Minute).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
exec .venv/bin/python -m app.watchdog
