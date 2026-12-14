import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app.audio import wav_duration, write_wav
from app.config import load_config
from app.tts.base import TTSSettings, Voice
from app.tts.chatterbox_engine import ChatterboxEngine, add_reference_voice

FAKE = Path(__file__).with_name("fake_chatterbox_worker.py")


@pytest.fixture
def engine(tmp_path):
    cfg = load_config()
    cfg["tts"]["chatterbox"] = {**cfg["tts"]["chatterbox"], "models_dir": str(tmp_path / "models")}
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "s3gen.pt").write_bytes(b"x")
    e = ChatterboxEngine(cfg, python=Path(sys.executable), worker=FAKE)
    yield e
    e.release()


def test_not_installed_lists_nothing(tmp_path):
    e = ChatterboxEngine(load_config(), python=tmp_path / "nope", worker=FAKE)
    assert e.list_voices(tmp_path) == []


def test_voices_builtin_and_references(engine, tmp_path):
    ref = tmp_path / "in.wav"
    write_wav(ref, np.zeros(24000 * 20, dtype=np.int16), 48000)  # 10 s bei 48 kHz
    target = add_reference_voice(ref, "Kommandantin Ära", tmp_path / "voices", max_seconds=15)
    assert target.name == "Kommandantin Ära.wav" and wav_duration(target) == pytest.approx(10, abs=0.1)
    ids = [v.id for v in engine.list_voices(tmp_path / "voices")]
    assert ids == ["chatterbox/eingebaut", "chatterbox/Kommandantin Ära"]


def test_synthesize_sentences_pause_and_parameters(engine, tmp_path):
    ref = tmp_path / "r.wav"
    v = Voice("chatterbox/r", "chatterbox", "r", ref)
    out = engine.synthesize("Hallo Welt. Wie geht's?", v, TTSSettings(1.0, 0.5, 0.8, 0.3), tmp_path / "o.wav")
    assert wav_duration(out) == pytest.approx(1.1 + 0.5 + 1.1, abs=0.02)
    pid = engine._proc.pid
    out2 = engine.synthesize("Kurz.", Voice("chatterbox/eingebaut", "chatterbox", "x", None),
                             TTSSettings(2.0, 0, 0.5, 0.5), tmp_path / "o2.wav")
    assert engine._proc.pid == pid  # Prozess bleibt für weiteres Probehören geladen
    assert wav_duration(out2) == pytest.approx(0.25, abs=0.03)  # Tempo 2 per atempo
    assert not list(tmp_path.glob("o_s*.wav"))  # Zwischendateien aufgeräumt (.log stammt vom Test-Worker)


def test_parameters_reach_worker(engine, tmp_path, monkeypatch):
    sent = []
    orig = engine._request
    monkeypatch.setattr(engine, "_request", lambda **kw: (sent.append(kw), orig(**kw))[1])
    engine.synthesize("Test.", Voice("chatterbox/r", "chatterbox", "r", tmp_path / "r.wav"),
                      TTSSettings(1.0, 0.3, 1.2, 0.3), tmp_path / "o.wav")
    assert sent[0]["exaggeration"] == 1.2 and sent[0]["cfg_weight"] == 0.3 and sent[0]["language"] == "de"
    assert sent[0]["ref"].endswith("r.wav")


def test_release_stops_process(engine, tmp_path):
    engine.synthesize("A.", Voice("chatterbox/eingebaut", "chatterbox", "x", None), TTSSettings(), tmp_path / "o.wav")
    proc = engine._proc
    engine.release()
    assert proc.poll() is not None and engine._proc is None


def test_errors_are_reported(engine, tmp_path, monkeypatch):
    v = Voice("chatterbox/eingebaut", "chatterbox", "x", None)
    with pytest.raises(RuntimeError, match="kaputt"):
        engine.synthesize("FEHLER hier.", v, TTSSettings(), tmp_path / "o.wav")
    engine.release()
    import app.tts.chatterbox_engine as m
    orig = m.subprocess.Popen
    monkeypatch.setattr(m.subprocess, "Popen", lambda args, **kw: orig(args + ["--fail-start"], **kw))
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        engine.synthesize("Hallo.", v, TTSSettings(), tmp_path / "o3.wav")


def test_pipeline_releases_tts_before_video(tmp_path):
    from PIL import Image
    from app.jobs import JobRequest, Pipeline
    from test_batch import LogTTS, LogVideo

    class Rel(LogTTS):
        released = 0

        def release(self):
            Rel.released += 1

    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    p = Pipeline(cfg, {"fake": Rel()}, {"fake": [Voice("fake/v", "fake", "v")]}, {"wan_s2v": LogVideo()})
    img = tmp_path / "b.png"
    Image.new("RGB", (64, 64)).save(img)
    p.run(JobRequest(img, "a" * 20, "fake/v", 1.0, 0.3, "none", "p", "quadratisch", "fast", 1,
                     expressiveness=0.9, cfg_weight=0.2))
    assert Rel.released == 1
    saved = json.loads(next((tmp_path / "o").glob("*/settings.json")).read_text())
    assert saved["expressiveness"] == 0.9 and saved["cfg_weight"] == 0.2


def test_status_messages_loading_and_sentences(engine, tmp_path):
    seen = []
    engine.status = seen.append
    v = Voice("chatterbox/eingebaut", "chatterbox", "x", None)
    engine.synthesize("Eins. Zwei.", v, TTSSettings(), tmp_path / "o.wav")
    assert seen[0].startswith("Lade Chatterbox-Modell") and seen[1].startswith("Chatterbox-Modell geladen")
    assert seen[2:] == ["Chatterbox spricht Satz 1/2", "Chatterbox spricht Satz 2/2"]
    seen.clear()
    engine.synthesize("Drei.", v, TTSSettings(), tmp_path / "o2.wav")
    assert seen == ["Chatterbox spricht Satz 1/1"]  # Modell bleibt geladen: keine Lademeldung mehr
