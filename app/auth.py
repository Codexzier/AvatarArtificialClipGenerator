"""Login für den Fernbetrieb. Gespeichert wird nur eine Prüfsumme (PBKDF2), nicht das Passwort.

Passwort setzen:  scripts/set_password.sh   (bzw. python -m app.auth)
"""
import argparse
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "avatargen" / "login.json"
ITERATIONS = 200_000


def _hash(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


def set_password(user: str, password: str, path: Path = DEFAULT_PATH) -> Path:
    if not user or not password:
        raise ValueError("Benutzername und Passwort dürfen nicht leer sein.")
    salt = secrets.token_bytes(16)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"user": user, "salt": salt.hex(), "iterations": ITERATIONS, "hash": _hash(password, salt, ITERATIONS).hex()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return path


def verifier(path: Path = DEFAULT_PATH):
    """Prüffunktion (user, password) -> bool für Gradio, oder None, wenn kein Login eingerichtet ist."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        salt, iterations, expected = bytes.fromhex(data["salt"]), int(data["iterations"]), bytes.fromhex(data["hash"])
        user = data["user"]
    except (OSError, ValueError, KeyError):
        return None

    def check(u: str, p: str) -> bool:
        # Benutzername ohne Rücksicht auf Groß-/Kleinschreibung und Leerzeichen am Rand: Handys schreiben das erste
        # Zeichen oft automatisch groß oder hängen ein Leerzeichen an. Das Passwort muss exakt stimmen.
        same_user = hmac.compare_digest((u or "").strip().casefold(), user.strip().casefold())
        return same_user & hmac.compare_digest(_hash(p or "", salt, iterations), expected)

    return check


def check_interactive(path: Path = DEFAULT_PATH) -> int:
    """Prüft Benutzername/Passwort direkt am Rechner (ohne Browser)."""
    check = verifier(path)
    if check is None:
        print("Kein Login eingerichtet:", path)
        return 1
    ok = check(input("Benutzername: "), getpass.getpass("Passwort: "))
    print("Anmeldedaten stimmen." if ok else "Anmeldedaten stimmen NICHT.")
    return 0 if ok else 1


def main() -> int:
    a = argparse.ArgumentParser(description="Login für den Fernbetrieb setzen oder prüfen")
    a.add_argument("--check", action="store_true", help="Anmeldedaten prüfen statt neu setzen")
    if a.parse_args().check:
        return check_interactive()
    user = input("Benutzername: ").strip()
    pw1 = getpass.getpass("Passwort: ")
    pw2 = getpass.getpass("Passwort wiederholen: ")
    if pw1 != pw2:
        print("Die Passwörter stimmen nicht überein.")
        return 1
    if len(pw1) < 8:
        print("Bitte mindestens 8 Zeichen verwenden.")
        return 1
    print("Gespeichert:", set_password(user, pw1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
