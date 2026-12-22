import json
import subprocess

import pytest
from PIL import Image

from app.audio import wav_duration
from app.config import load_config
from app.jobs import JobRequest, Pipeline
from app.pipeline import AudioTooLongError
from app.profiles import get_profile, is_export, is_segments, split_paragraphs
from app.tts.base import Voice
from app.ui import build_ui, paragraph_info
from app.video_post import video_duration
from test_batch import LogTTS, LogVideo

TEXT = "Guten Abend.\nHier die Nachrichten.\n\n" + "b" * 40 + "\n\n   \n" + "c" * 30


@pytest.fixture
def news(tmp_path):
    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    eng = LogVideo()
    LogTTS.log = []
    p = Pipeline(cfg, {"fake": LogTTS()}, {"fake": [Voice("fake/v", "fake", "v")]}, {"wan_s2v": eng})
    img = tmp_path / "b.png"
    Image.new("RGB", (64, 64)).save(img)
    return p, eng, img, tmp_path


def req(img, text=TEXT, **kw):
    return JobRequest(img, text, "fake/v", 1.0, 0.3, "none", "p", "quadratisch", "fast", None,
                      profile="nachrichtensprecher", name="abend", **kw)


def test_profile_flags_and_split():
    cfg = load_config()
    p = get_profile(cfg, "nachrichtensprecher")
    assert is_segments(p) and not is_export(p) and p["label"] == "Nachrichtensprecher"
    assert is_export(get_profile(cfg, "mondschuerfer")) and not is_segments(get_profile(cfg, "mondschuerfer"))
    assert split_paragraphs(TEXT) == ["Guten Abend. Hier die Nachrichten.", "b" * 40, "c" * 30]
    assert split_paragraphs("  \n\n ") == []


def test_paragraph_info_shows_estimate_and_remaining():
    cfg = load_config()
    p = get_profile(cfg, "nachrichtensprecher")
    info = paragraph_info("a" * 70 + "\n\n" + "b" * 200, cfg, p)
    assert "Absatz 1: ≈ 5.0 s · noch ca. 5.0 s frei" in info and "Absatz 2" in info and "zu lang" in info
    assert "2 Teilen" in info
    assert "Leerzeile" in paragraph_info("", cfg, p)


def test_run_segments_audio_first_same_seed_and_joined(news):
    p, eng, img, tmp = news
    run_dir, info = p.run_segments(req(img))
    kinds = [k for k, _ in LogTTS.log]
    assert kinds == ["tts"] * 3 + ["video"] * 3  # erst alle Absätze sprechen, dann die Videos
    assert [c[1] for c in eng.calls] == [True, True, False]  # Modelle bleiben bis zum letzten Teil geladen
    assert len({c[2] for c in eng.calls}) == 1  # gleicher Seed für alle Teile
    # Absatzpause 0,4 s an Absatz 1 und 2, nicht am letzten
    assert [round(d, 1) for _, d in LogTTS.log[3:]] == [3.8, 4.4, 3.0]
    out = run_dir / "abend.mp4"
    assert video_duration(out) == pytest.approx(3.8 + 4.4 + 3.0, abs=0.15)
    assert sorted(x.name for x in run_dir.iterdir()) == ["abend.mp4", "audio.wav", "input.png", "settings.json",
                                                         "teil_01.mp4", "teil_02.mp4", "teil_03.mp4"]
    saved = json.loads((run_dir / "settings.json").read_text())
    assert saved["segments"] == 3 and saved["paragraphs"][1]["text"] == "b" * 40 and saved["transition"] == "cut"
    assert eng.released == 1


def test_crossfade_shortens_by_overlaps(news):
    p, eng, img, _ = news
    run_dir, info = p.run_segments(req(img, transition="crossfade"))
    assert video_duration(run_dir / "abend.mp4") == pytest.approx(3.8 + 4.4 + 3.0 - 2 * 0.3, abs=0.15)
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                              str(run_dir / "abend.mp4")], capture_output=True, text=True).stdout.split()
    assert sorted(streams) == ["aac", "h264"]


def test_too_long_paragraph_names_it_and_starts_no_video(news):
    p, eng, img, _ = news
    with pytest.raises(AudioTooLongError, match="Absatz 2"):
        p.run_segments(req(img, text="kurz.\n\n" + "x" * 120))
    assert eng.calls == []


def test_preview_segments(news):
    p, _, img, _ = news
    wav, lengths = p.preview_segments(req(img))
    assert [round(x, 1) for x in lengths] == [3.8, 4.4, 3.0]
    assert wav_duration(wav) == pytest.approx(sum(lengths), abs=0.05)


def test_ui_builds_with_profiles(news):
    p, _, _, _ = news
    assert build_ui(p) is not None


def test_tracker_follows_each_paragraph(news):
    from app.jobs import SegmentProgress
    p, eng, img, _ = news
    snapshots = []
    tracker = SegmentProgress()
    orig = eng.generate

    def spy(*a, **kw):  # Zustand zu Beginn jedes Videos merken
        snapshots.append([(it["state"], round(it["frac"], 1)) for it in tracker.items])
        return orig(*a, **kw)

    eng.generate = spy
    p.run_segments(req(img), None, tracker)
    assert snapshots[0] == [("Video", 0.0), ("Sprache fertig", 0.0), ("Sprache fertig", 0.0)]
    assert snapshots[2] == [("fertig", 1.0), ("fertig", 1.0), ("Video", 0.0)]
    assert [it["state"] for it in tracker.items] == ["fertig"] * 3 and tracker.overall == 1.0
    assert tracker.items[1]["detail"].startswith("4.4 s Audio · ") and "Rechenzeit" in tracker.items[1]["detail"]


def test_tracker_marks_failed_paragraph(news):
    from app.jobs import SegmentProgress
    p, eng, img, _ = news
    eng.fail_on = {2}
    tracker = SegmentProgress()
    with pytest.raises(RuntimeError):
        p.run_segments(req(img), None, tracker)
    assert [it["state"] for it in tracker.items] == ["fertig", "Fehler", "Sprache fertig"]


def test_segment_html_renders_bars():
    from app.jobs import SegmentProgress
    from app.ui import segment_html
    t = SegmentProgress()
    t.start(["Erster <Absatz>", "Zweiter"])
    t.update(1, state="Video", frac=0.45, detail="Schritt 2/4")
    out = segment_html(t)
    assert "Absatz 1</b> · Video · Schritt 2/4" in out and "width:45%" in out and "&lt;Absatz&gt;" in out


def test_v2v_profile_flag():
    from app.profiles import is_v2v
    cfg = load_config()
    p = get_profile(cfg, "entwurf_v2v")
    assert is_v2v(p) and p["label"] == "Entwurfs Video zu Video"
    assert not is_export(p) and not is_segments(p) and not is_v2v(get_profile(cfg, "nachrichtensprecher"))
