#!/usr/bin/env bash
# Setzt Benutzername und Passwort für den Fernbetrieb (gespeichert in ~/.config/avatargen/login.json).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
exec .venv/bin/python -m app.auth
