#!/usr/bin/env bash
# Startet die Weboberfläche im Servermodus (Heimnetz, mit Login). Wird vom Dienst avatargen-app genutzt.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
exec .venv/bin/python -m app.main --server
