"""Wächter (jede Minute per systemd-Timer): startet App oder ComfyUI neu, wenn sie wiederholt nicht antworten.

Prüft nur Dienste, die als systemd-Benutzerdienst laufen. Nach einem Neustart gibt es eine Schonfrist, weil ComfyUI
und die App eine Weile zum Starten brauchen. Protokoll: .work/watchdog.log
"""
import json
import time
import urllib.request
from pathlib import Path

from app import services
from app.config import load_config, resolve_path


def responds(url: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status < 500
    except Exception:
        return False


def check_once(checks: dict, state_path: Path, log_path: Path, failures: int = 3, grace: float = 180,
               is_active=services.is_active, restart=services.restart, now=time.time) -> dict:
    """checks: Name -> (Unit, Prüffunktion). Gibt den neuen Zustand zurück."""
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError):
        state = {}
    for name, (unit, ok) in checks.items():
        s = state.setdefault(name, {"fails": 0, "restarted": 0})
        if not is_active(unit) or now() - s["restarted"] < grace:
            continue  # kein Dienst oder gerade neu gestartet
        if ok():
            s["fails"] = 0
            continue
        s["fails"] += 1
        if s["fails"] >= failures:
            done = restart(unit)
            s.update(fails=0, restarted=now())
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name} antwortet nicht -> "
                        f"{unit} neu gestartet{'' if done else ' (FEHLGESCHLAGEN)'}\n")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state))
    return state


def main() -> int:
    cfg = load_config()
    w = cfg.get("server", {}).get("watchdog", {})
    timeout = w.get("timeout", 20)
    work = resolve_path(cfg["paths"]["work_dir"])
    app_url = f"http://127.0.0.1:{cfg['ui']['port']}/"
    comfy_url = f"http://{cfg['comfyui']['host']}:{cfg['comfyui']['port']}/system_stats"
    checks = {"App": (services.APP, lambda: responds(app_url, timeout)),
              "ComfyUI": (services.COMFY, lambda: responds(comfy_url, timeout))}
    check_once(checks, work / "watchdog_state.json", work / "watchdog.log", w.get("failures", 3), w.get("grace", 180))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
