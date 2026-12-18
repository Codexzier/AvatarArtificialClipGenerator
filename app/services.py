"""systemd-Benutzerdienste für den Fernbetrieb: ComfyUI, App und Wächter starten automatisch und nach Abstürzen neu.

python -m app.services install | uninstall | status
"""
import subprocess
import sys
from pathlib import Path

from app.config import ROOT

COMFY = "avatargen-comfyui.service"
APP = "avatargen-app.service"
WATCHDOG = "avatargen-watchdog.service"
TIMER = "avatargen-watchdog.timer"
UNIT_DIR = Path.home() / ".config" / "systemd" / "user"


def _exec(path: Path) -> str:
    """Pfad für ExecStart= in Anführungszeichen (Leerzeichen, %, $ und \\ maskiert)."""
    s = str(path).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{s}"'


def render_units(root: Path = ROOT) -> dict[str, str]:
    scripts = root / "scripts"
    return {
        COMFY: f"""[Unit]
Description=Sprechendes Bild: ComfyUI (Video-Backend)

[Service]
Type=simple
ExecStart={_exec(scripts / "start_comfyui.sh")}
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
""",
        APP: f"""[Unit]
Description=Sprechendes Bild: Weboberfläche
Wants={COMFY}
After={COMFY}

[Service]
Type=simple
ExecStart={_exec(scripts / "run_server.sh")}
Environment=GRADIO_ANALYTICS_ENABLED=False
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
""",
        WATCHDOG: f"""[Unit]
Description=Sprechendes Bild: Wächter (startet hängende Dienste neu)

[Service]
Type=oneshot
ExecStart={_exec(scripts / "watchdog.sh")}
""",
        TIMER: f"""[Unit]
Description=Sprechendes Bild: Wächter jede Minute

[Timer]
OnBootSec=3min
OnUnitActiveSec=1min
Unit={WATCHDOG}

[Install]
WantedBy=timers.target
""",
    }


def systemctl(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, check=check)


def is_active(unit: str) -> bool:
    try:
        return systemctl("is-active", "--quiet", unit).returncode == 0
    except FileNotFoundError:
        return False


def restart(unit: str) -> bool:
    try:
        return systemctl("restart", unit).returncode == 0
    except FileNotFoundError:
        return False


def install(unit_dir: Path = UNIT_DIR, root: Path = ROOT, start: bool = True) -> list[Path]:
    unit_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in render_units(root).items():
        (unit_dir / name).write_text(text, encoding="utf-8")
        written.append(unit_dir / name)
    if start:
        systemctl("daemon-reload", check=True)
        systemctl("enable", "--now", COMFY, APP, TIMER, check=True)
    return written


def uninstall(unit_dir: Path = UNIT_DIR) -> None:
    systemctl("disable", "--now", TIMER, APP, COMFY)
    for name in render_units():
        (unit_dir / name).unlink(missing_ok=True)
    systemctl("daemon-reload")


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    if cmd == "install":
        for p in install():
            print("geschrieben:", p)
        print("Dienste gestartet. Status: systemctl --user status avatargen-app")
    elif cmd == "uninstall":
        uninstall()
        print("Dienste entfernt.")
    else:
        for unit in (COMFY, APP, TIMER):
            print(f"{unit:<32} {'läuft' if is_active(unit) else 'aus'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
