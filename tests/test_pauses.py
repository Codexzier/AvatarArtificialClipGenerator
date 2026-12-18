import numpy as np
import pytest
from PIL import Image

from app.audio import read_wav, wav_duration
from app.config import load_config
from app.jobs import JobRequest, Pipeline
from app.pipeline import AudioTooLongError, make_audio
from app.text_markup import split_pauses, strip_pauses
from app.tts.base import TTSSettings, Voice
from app.ui import char_info, paragraph_info
from test_batch import LogTTS, LogVideo

V = Voice("fake/v", "fake", "v")


def test_split_and_strip():
    assert split_pauses("Hallo [pause 1s] Welt [PAUSE 0,5s][pause 500ms] Ende.") == [
        ("Hallo", 1.0), ("Welt", 0.5), ("", 0.5), ("Ende.", 0.0)]
    assert split_pauses("[pause 9s]Start") == [("", 5.0), ("Start", 0.0)]  # höchstens 5 s
    assert split_pauses("ohne") == [("ohne", 0.0)]
    assert strip_pauses("a [pause 2s] b") == ("a  b", 2.0)
    assert strip_pauses("[pause abc] bleibt") == ("[pause abc] bleibt", 0.0)  # ungültig -> normaler Text


def test_make_audio_inserts_pauses_and_lead_in(tmp_path):
    LogTTS.log = []
    r = make_audio("a" * 10 + " [pause 1s] " + "b" * 10, LogTTS(), V, TTSSettings(), "none", tmp_path, 10, lead_in=1.5)
    assert [t for _, t in LogTTS.log] == ["a" * 10, "b" * 10]  # Markierung wird nicht gesprochen
    assert r.duration == pytest.approx(1.5 + 1.0 + 1.0 + 1.0, abs=0.02)
    data, rate = read_wav(r.path)
    assert not data[: int(1.5 * rate)].any()  # Vorlauf ist Stille
    assert not data[int(2.6 * rate): int(3.4 * rate)].any()  # Pause ist Stille
    assert not list(tmp_path.glob("*_p*.wav"))  # Zwischenstücke aufgeräumt


def test_pause_at_start_and_empty_text(tmp_path):
    r = make_audio("[pause 0,5s]" + "c" * 10, LogTTS(), V, TTSSettings(), "none", tmp_path, 10)
    assert r.duration == pytest.approx(1.5, abs=0.02)
    with pytest.raises(ValueError):
        make_audio("[pause 1s]", LogTTS(), V, TTSSettings(), "none", tmp_path, 10)


def test_limit_counts_lead_in(tmp_path):
    with pytest.raises(AudioTooLongError, match="inklusive 1 s Vorlauf"):
        make_audio("x" * 95, LogTTS(), V, TTSSettings(), "none", tmp_path, 10, lead_in=1.0)


def test_news_lead_in_only_before_first_paragraph(tmp_path):
    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    LogTTS.log = []
    p = Pipeline(cfg, {"fake": LogTTS()}, {"fake": [V]}, {"wan_s2v": LogVideo()})
    img = tmp_path / "b.png"
    Image.new("RGB", (64, 64)).save(img)
    req = JobRequest(img, "a" * 20 + "\n\n" + "b" * 20, "fake/v", 1.0, 0.3, "none", "p", "quadratisch", "fast",
                     profile="nachrichtensprecher", lead_in=1.0)
    _, lengths = p.preview_segments(req)
    assert [round(x, 1) for x in lengths] == [1.0 + 2.0 + 0.4, 2.0]


def test_counter_texts_include_pauses_and_lead_in():
    cfg = load_config()
    assert char_info("a" * 14 + "[pause 2s]", cfg, 1.0).startswith("14 Zeichen ≈ 4.0 s (inkl. 3.0 s Vorlauf/Pausen)")
    prof = {"max_segment_seconds": 10}
    info = paragraph_info("a" * 14 + "\n\n" + "b" * 14 + " [pause 1s]", cfg, prof, 1.0, 2.0)
    assert "Absatz 1: ≈ 3.0 s" in info and "Absatz 2: ≈ 2.1 s" in info and "Gesamt ≈ 5 s" in info
