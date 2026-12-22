import json

import pytest
from PIL import Image

from app.config import load_config
from app.eta import Eta, fmt, history_estimate
from app.jobs import JobRequest, Pipeline
from app.tts.base import Voice
from test_batch import LogTTS, LogVideo


def test_fmt():
    assert fmt(None) == "–" and fmt(0) == "0:00" and fmt(65.4) == "1:05" and fmt(3725) == "1:02:05"


def test_eta_ignores_loading_time_and_uses_step_rate():
    clock = {"t": 0.0}
    eta = Eta(start_at=0.06, now=lambda: clock["t"])
    eta.update(0.05)
    clock["t"] = 60  # Modell laden: 60 s ohne Fortschritt
    assert eta.remaining() is None and "wird geschätzt" in eta.text()
    eta.update(0.1)  # erster Rechenschritt
    clock["t"] = 70
    eta.update(0.2)  # 10 % in 10 s -> Rest 80 % = 80 s (nicht aus den 70 s seit Start hochgerechnet)
    assert eta.remaining() == pytest.approx(80, abs=0.5)
    assert eta.text() == "Laufzeit 1:10 · Rest ca. 1:20"
    eta.update(1.0)
    assert eta.remaining() == 0


def test_eta_prior_before_steps():
    clock = {"t": 0.0}
    eta = Eta(prior=120, now=lambda: clock["t"])
    clock["t"] = 30
    assert eta.remaining() == 90
    clock["t"] = 200
    assert eta.remaining() == 0


def _run(outputs, name, **s):
    d = outputs / name
    d.mkdir(parents=True)
    (d / "v.mp4").write_bytes(b"x")
    (d / "settings.json").write_text(json.dumps(s))


def test_history_estimate(tmp_path):
    out = tmp_path / "o"
    _run(out, "a", duration_s=100, audio_seconds=5, quality="fast", width=480, height=480)
    _run(out, "b", duration_s=300, audio_seconds=10, quality="fast", width=480, height=480)
    _run(out, "c", duration_s=999, audio_seconds=5, quality="high", width=480, height=480)  # andere Stufe
    _run(out, "d", audio_seconds=5, quality="fast", width=480, height=480)  # alter Lauf ohne Dauer
    _run(out, "e", duration_s=50, quality="fast", width=832, height=480, frames=121)  # Video->Video
    assert history_estimate(out, "fast", 480, 480, 8.0) == pytest.approx((160 + 240) / 2)  # Median von 20 und 30 s/s
    assert history_estimate(out, "fast", 832, 480, kind="v2v") == 50
    assert history_estimate(out, "normal", 480, 480, 8.0) is None


def test_runs_store_duration(tmp_path):
    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    p = Pipeline(cfg, {"fake": LogTTS()}, {"fake": [Voice("fake/v", "fake", "v")]}, {"wan_s2v": LogVideo()})
    img = tmp_path / "b.png"
    Image.new("RGB", (64, 64)).save(img)
    run_dir, info = p.run(JobRequest(img, "a" * 20, "fake/v", 1.0, 0.3, "none", "p", "quadratisch", "fast"))
    saved = json.loads((run_dir / "settings.json").read_text())
    assert saved["duration_s"] >= 0 and len(saved["started_at"]) == 19
    news_dir, _ = p.run_segments(JobRequest(img, "a" * 10 + "\n\n" + "b" * 10, "fake/v", 1.0, 0.3, "none", "p",
                                            "quadratisch", "fast", profile="nachrichtensprecher"))
    assert "duration_s" in json.loads((news_dir / "settings.json").read_text())
