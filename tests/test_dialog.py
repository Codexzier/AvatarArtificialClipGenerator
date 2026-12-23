import json

import pytest
from PIL import Image

from app.config import load_config
from app.dialog import dialog_info, parse_bulk, parse_rows, parse_speaker
from app.jobs import JobRequest, Pipeline, SegmentProgress
from app.profiles import get_profile, is_dialog, is_news, is_segments
from app.tts.base import Voice
from test_batch import LogTTS, LogVideo


def test_profile_and_parsing():
    cfg = load_config()
    p = get_profile(cfg, "komoedie")
    assert p["label"] == "Komödie" and is_dialog(p) and is_segments(p) and not is_news(p)
    assert [parse_speaker(x) for x in ("1", " 2 ", "S2", "Sprecher 1", "sprecher2", "3", "", None)] == [1, 2, 2, 1, 2, None, None, None]
    assert parse_rows([["1", "Hallo."], ["2", "  "], ["Sprecher 2", " Na? "], ["", ""]]) == [(1, "Hallo."), (2, "Na?")]
    with pytest.raises(ValueError, match="Zeile 2"):
        parse_rows([["1", "a"], ["x", "b"]])
    assert parse_bulk("1: Wo ist die Kapsel?\n2 - Hinter dem Krater,\nChefin.\n\nS1) Gut.") == [
        ["1", "Wo ist die Kapsel?"], ["2", "Hinter dem Krater, Chefin."], ["1", "Gut."]]


def test_dialog_info():
    cfg = load_config()
    info = dialog_info([(1, "a" * 28), (2, "b" * 200)], cfg, get_profile(cfg, "komoedie"), 1.0, 1.0)
    assert "Zeile 1 (Sprecher 1): ≈ 3.0 s" in info and "Zeile 2 (Sprecher 2)" in info and "zu lang" in info


@pytest.fixture
def setup(tmp_path):
    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    tts, eng = LogTTS(), LogVideo()
    LogTTS.log = []
    voices = {"fake": [Voice("fake/anna", "fake", "anna"), Voice("fake/bert", "fake", "bert")]}
    p = Pipeline(cfg, {"fake": tts}, voices, {"wan_s2v": eng})
    img1, img2 = tmp_path / "anna.png", tmp_path / "bert.png"
    Image.new("RGB", (64, 64), (200, 0, 0)).save(img1)
    Image.new("RGB", (64, 64), (0, 0, 200)).save(img2)
    return p, eng, img1, img2, tmp_path


def req(img1, img2, dialog, **kw):
    return JobRequest(img1, "", "fake/anna", 1.0, 0.3, "none", "p", "quadratisch", "fast", None, profile="komoedie",
                      name="sketch", image2=img2, voice2_id="fake/bert", dialog=dialog, **kw)


def test_run_dialog_uses_speaker_voice_and_image(setup, monkeypatch):
    p, eng, img1, img2, tmp = setup
    seen_voices, seen_images = [], []
    orig_prepare = p.prepare_audio
    monkeypatch.setattr(p, "prepare_audio", lambda r, status=None: (seen_voices.append(r.voice_id), orig_prepare(r, status))[1])
    orig_gen = eng.generate
    eng.generate = lambda image, *a, **k: (seen_images.append(image.name), orig_gen(image, *a, **k))[1]
    tracker = SegmentProgress()
    dialog = [(1, "a" * 20), (2, "b" * 30), (1, "c" * 10)]
    run_dir, info = p.run_segments(req(img1, img2, dialog, lead_in=1.0), None, tracker)
    assert [k for k, _ in LogTTS.log] == ["tts"] * 3 + ["video"] * 3  # erst alle Zeilen sprechen
    assert seen_voices == ["fake/anna", "fake/bert", "fake/anna"]
    assert seen_images == ["anna.png", "bert.png", "anna.png"]
    # Vorlauf 1 s nur vor Zeile 1, 0,3 s Pause nach jeder Zeile außer der letzten
    assert [round(d, 1) for _, d in LogTTS.log[3:]] == [1.0 + 2.0 + 0.3, 3.0 + 0.3, 1.0]
    assert [it["label"] for it in tracker.items] == ["Zeile 1 (Sprecher 1)", "Zeile 2 (Sprecher 2)", "Zeile 3 (Sprecher 1)"]
    assert len({c[2] for c in eng.calls}) == 1  # gleicher Seed
    saved = json.loads((run_dir / "settings.json").read_text())
    assert [x["speaker"] for x in saved["paragraphs"]] == [1, 2, 1] and saved["voice2"] == "fake/bert"
    assert saved["text"].startswith("1: aaaa") and saved["image2"] == "bert.png"
    assert (run_dir / "sprecher2.png").exists() and (run_dir / "sketch.mp4").exists()


def test_preview_without_images_and_errors(setup):
    p, eng, img1, img2, _ = setup
    _, lengths = p.preview_segments(req(None, None, [(1, "a" * 10), (2, "b" * 10)]))
    assert [round(x, 1) for x in lengths] == [1.3, 1.0]
    with pytest.raises(ValueError, match="Sprecher 2"):
        p.run_segments(req(img1, None, [(1, "a" * 10)]))
    with pytest.raises(ValueError, match="Dialogzeilen"):
        p.run_segments(req(img1, img2, []))
    from app.pipeline import AudioTooLongError
    with pytest.raises(AudioTooLongError, match="Zeile 2 \\(Sprecher 2\\).*Zeile teilen"):
        p.run_segments(req(img1, img2, [(1, "kurz."), (2, "x" * 150)]))
    assert eng.calls == []
