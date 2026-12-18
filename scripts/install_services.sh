#!/usr/bin/env bash
# Richtet den Fernbetrieb ein: ComfyUI, App und Wächter als systemd-Benutzerdienste (automatischer Neustart).
# Vorher: scripts/set_password.sh   Danach einmalig (damit die Dienste ohne Anmeldung laufen):
#   sudo loginctl enable-linger "$USER"
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
[ -f "${XDG_CONFIG_HOME:-$HOME/.config}/avatargen/login.json" ] || { echo "Zuerst ein Passwort setzen: scripts/set_password.sh"; exit 1; }
.venv/bin/python -m app.services install
loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q "Linger=yes" || echo "Hinweis: einmalig 'sudo loginctl enable-linger $USER' ausführen, damit die Dienste auch ohne Anmeldung laufen."
echo "Erreichbar unter: http://$(hostname -I 2>/dev/null | awk '{print $1}'):$(.venv/bin/python -c 'from app.config import load_config; print(load_config()["ui"]["port"])')"
