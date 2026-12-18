import json
import shutil
import subprocess

import pytest

from app import auth, services, watchdog
from app.system_info import describe, gpu_status


def test_password_roundtrip_and_file_mode(tmp_path):
    path = tmp_path / "cfg" / "login.json"
    assert auth.verifier(path) is None
    auth.set_password("chef", "geheim123", path)
    data = json.loads(path.read_text())
    assert "geheim123" not in path.read_text() and data["user"] == "chef"
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    check = auth.verifier(path)
    assert check("chef", "geheim123") and not check("chef", "falsch") and not check("andere", "geheim123")
    assert check("Chef ", "geheim123")  # Handy: Großbuchstabe am Anfang, Leerzeichen am Ende
    assert not check("chef", "Geheim123") and not check("chef", "geheim123 ")  # Passwort bleibt exakt
    with pytest.raises(ValueError):
        auth.set_password("", "x", path)


def test_units_quote_paths_with_spaces(tmp_path):
    root = tmp_path / "Artificial Intelligence" / "100% $Projekt"
    units = services.render_units(root)
    assert set(units) == {services.COMFY, services.APP, services.WATCHDOG, services.TIMER}
    exe = units[services.APP].split("ExecStart=")[1].splitlines()[0]
    assert exe == f'"{str(root).replace("%", "%%").replace("$", "$$")}/scripts/run_server.sh"'
    assert "Restart=always" in units[services.COMFY] and "Restart=always" in units[services.APP]
    assert f"After={services.COMFY}" in units[services.APP] and "OnUnitActiveSec=1min" in units[services.TIMER]


@pytest.mark.skipif(not shutil.which("systemd-analyze"), reason="systemd-analyze nicht vorhanden")
def test_units_pass_systemd_verify(tmp_path):
    import os
    root = tmp_path / "mit Leer zeichen"
    (root / "scripts").mkdir(parents=True)
    for name in ("start_comfyui.sh", "run_server.sh", "watchdog.sh"):
        f = root / "scripts" / name
        f.write_text("#!/bin/sh\n")
        f.chmod(0o755)
    written = services.install(tmp_path / "units", root, start=False)
    runtime = tmp_path / "xdg"
    runtime.mkdir(mode=0o700)
    env = {**os.environ, "XDG_RUNTIME_DIR": str(runtime)}

    def verify(*files):
        return subprocess.run(["systemd-analyze", "verify", "--user", *map(str, files)], capture_output=True,
                              text=True, env=env)

    r = verify(*written)
    if "Failed to initialize manager" in r.stderr:
        pytest.skip("systemd-analyze kann hier nicht prüfen")
    assert r.returncode == 0, r.stderr
    (root / "scripts" / "run_server.sh").unlink()  # Gegenprobe: fehlendes Skript muss auffallen
    bad = verify(tmp_path / "units" / services.APP)
    assert bad.returncode != 0 and "run_server.sh" in bad.stderr


def test_watchdog_restarts_after_repeated_failures(tmp_path):
    clock = {"t": 1000.0}
    restarted = []
    health = {"App": True, "ComfyUI": False}
    checks = {name: (unit, lambda n=name: health[n]) for name, unit in (("App", services.APP), ("ComfyUI", services.COMFY))}
    run = lambda: watchdog.check_once(checks, tmp_path / "s.json", tmp_path / "w.log", failures=3, grace=180,  # noqa: E731
                                      is_active=lambda u: True, restart=lambda u: restarted.append(u) or True,
                                      now=lambda: clock["t"])
    for _ in range(2):
        run(); clock["t"] += 60
    assert restarted == []  # erst nach 3 Fehlschlägen in Folge
    run(); clock["t"] += 60
    assert restarted == [services.COMFY]
    run(); clock["t"] += 60
    run(); clock["t"] += 60
    run()
    assert restarted == [services.COMFY]  # Schonfrist nach dem Neustart
    assert "ComfyUI antwortet nicht" in (tmp_path / "w.log").read_text()


def test_watchdog_ignores_units_not_running_as_service(tmp_path):
    restarted = []
    watchdog.check_once({"App": (services.APP, lambda: False)}, tmp_path / "s.json", tmp_path / "w.log", failures=1,
                        is_active=lambda u: False, restart=restarted.append)
    assert restarted == []


def test_watchdog_recovery_resets_counter(tmp_path):
    seq = iter([False, False, True, False, False])
    restarted = []
    for _ in range(5):
        watchdog.check_once({"App": (services.APP, lambda: next(seq))}, tmp_path / "s.json", tmp_path / "w.log",
                            failures=3, is_active=lambda u: True, restart=restarted.append)
    assert restarted == []


def test_gpu_status_parsing_and_text():
    answers = {"--query-gpu=name,memory.total,memory.used": [["NVIDIA GeForce RTX 4070 SUPER", "12282", "9110"]],
               "--query-compute-apps=pid,process_name,used_memory": [["4242", "/home/x/ComfyUI/.venv/bin/python", "8700"],
                                                                     ["777", "/usr/bin/ollama", "300"]]}
    status = gpu_status(lambda args: answers[args[0]])
    assert status["gpus"][0]["used"] == 9110 and status["processes"][1]["pid"] == 777
    text = describe(status, {4242: "ComfyUI dieser App"})
    assert "8.9 von 12.0 GB belegt (74 %)" in text and "ollama (PID 777)" in text and "**ComfyUI dieser App**" in text
    assert "Keine NVIDIA" in describe(None)


def test_server_mode_requires_password(monkeypatch, tmp_path):
    from app import main as app_main
    monkeypatch.setattr(auth, "DEFAULT_PATH", tmp_path / "fehlt.json")
    monkeypatch.setattr(auth.verifier, "__defaults__", (tmp_path / "fehlt.json",))
    with pytest.raises(SystemExit, match="set_password"):
        app_main.main(["--server"])
