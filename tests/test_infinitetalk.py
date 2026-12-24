import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from app.audio import read_wav, wav_duration, write_wav
from app.config import load_config
from app.engines.base import VideoSettings
from app.engines.infinitetalk import (FIRST_MAX, MOTION, NODE, InfiniteTalkEngine, build_workflow, make_masks,
                                      plan_chunks, speaker_tracks, window)
from app.jobs import JobRequest, Pipeline, SegmentProgress
from app.tts.base import Voice
from app.video_post import video_duration
from test_batch import LogTTS, LogVideo

MODELS = load_config()["engines"]["infinitetalk"]


@pytest.mark.parametrize("parts", [
    [(1, 2.3), (2, 1.9), (1, 0.9)], [(1, 3.24)], [(1, 7.5)], [(2, 1.0), (1, 10.3), (2, 0.4)], [(1, 0.1)],
    [(1, 1.3), (2, 0.4), (1, 0.35), (2, 9.7), (1, 4.44), (2, 2.0)], [(1, 0.2), (2, 3.0)]])
def test_plan_chunks_rules(parts):
    chunks = plan_chunks(parts)
    total = sum(d for _, d in parts) * 25
    assert chunks[0].start == 0 and chunks[0].length <= FIRST_MAX
    pos = 0
    for c in chunks:
        assert c.start == pos and (c.length - 1) % 4 == 0 and c.length <= 81  # gültige Länge für den Node
        assert c.speaker == parts[c.part][0]
        if c is not chunks[-1]:
            assert c.length >= MOTION  # genug Kontext für den nächsten Abschnitt
        pos += c.new
    assert total <= pos < total + 4  # alles abgedeckt, höchstens 3 Bilder Überhang
    # Sprecherwechsel liegen höchstens 3 Bilder vor dem Zeilenende (also in der Pause danach)
    t = 0.0
    for i, (_, d) in enumerate(parts[:-1]):
        t += d
        later = [c for c in chunks if c.part > i]
        if later and later[0].start > 0 and later[0].part == i + 1 and d * 25 > 12:
            assert round(t * 25) - 3 <= later[0].start <= round(t * 25)


def test_tracks_window_masks():
    a, b = np.full(16000, 100, np.int16), np.full(8000, 200, np.int16)
    tr = speaker_tracks([(1, a), (2, b), (1, a)])
    assert len(tr[1]) == len(tr[2]) == 40000
    assert tr[1][:16000].min() == 100 and tr[1][16000:24000].max() == 0 and tr[2][16000:24000].min() == 200
    w = window(tr[2], 20, 30)   # Bilder 20..49 = 0,8..2,0 s
    assert len(w) == 30 * 640 and w[:3200].max() == 0 and w[3200:3200 + 8000].min() == 200 and w[-1] == 0
    assert window(tr[1], 990, 20).max() == 0  # hinter dem Ende: Stille
    left, right = make_masks(832, 480)
    l, r = np.array(left)[..., 0], np.array(right)[..., 0]
    assert l[:, :416].min() == 255 and l[:, 416:].max() == 0 and (l + r == 255).all()


def test_build_workflow_chain_and_masks():
    chunks = plan_chunks([(1, 2.3), (2, 1.9), (1, 0.9)])
    s = VideoSettings(prompt="zwei reden", width=832, height=480, steps=6, seed=7)
    g, samplers = build_workflow(MODELS, s, "bild.png", {1: "m1.png", 2: "m2.png"}, ["a0", "a1", "a2"], "q.wav",
                                 chunks, "avatargen/x/frame")
    talks = [k for k, n in g.items() if n["class_type"] == NODE]
    assert len(talks) == len(samplers) == 3
    t0, t1 = g[talks[0]]["inputs"], g[talks[1]]["inputs"]
    assert t0["mode"] == "two_speakers" and "previous_frames" not in t0 and t0["length"] == chunks[0].length
    # Abschnitt 2: Sprecher 2 spricht -> seine Maske ist Maske 1, Kontext = letzte 9 Bilder von Abschnitt 1
    assert t1["mode.mask_1"] == ["11", 0] and t1["mode.mask_2"] == ["10", 0] and t0["mode.mask_1"] == ["10", 0]
    ctx = g[t1["previous_frames"][0]]
    assert ctx["inputs"]["batch_index"] == chunks[0].length - MOTION and ctx["inputs"]["length"] == MOTION
    saves = sorted((k for k, n in g.items() if n["class_type"] == "SaveImage"), key=str)
    assert [g[g[k]["inputs"]["images"][0]]["inputs"]["length"] for k in saves] == [c.new for c in chunks]
    assert g[g[saves[1]]["inputs"]["images"][0]]["inputs"]["batch_index"] == MOTION
    assert all(len(k) == 4 for k in saves)  # gleich lange IDs -> richtige Reihenfolge beim Herunterladen
    for node in g.values():  # alle Verweise zeigen auf vorhandene Nodes
        for v in node["inputs"].values():
            if isinstance(v, list):
                assert v[0] in g
    assert g["8"]["class_type"] == "ConditioningZeroOut" and g["2"]["inputs"]["lora_name"] == MODELS["lora"]
    assert g[g[samplers[0]]["inputs"]["sigmas"][0]]["inputs"]["steps"] == 6


class FakeComfy:
    def __init__(self, tmp, has=True):
        self.tmp, self.has, self.uploads, self.freed, self.graph = tmp, has, {}, False, None

    def is_up(self): return True
    def has_node(self, name): return self.has
    def interrupt(self): pass
    def free(self): self.freed = True

    def upload(self, path, name=None):
        self.uploads[name] = path.read_bytes()
        return name

    def run(self, graph, cb):
        self.graph = graph
        outputs = {}
        for k, n in graph.items():
            if n["class_type"] == "SamplerCustomAdvanced":
                cb(k, 3, 6)
                cb(k, 6, 6)
            if n["class_type"] == "SaveImage":
                count = graph[n["inputs"]["images"][0]]["inputs"]["length"]
                outputs[k] = {"images": [{"filename": f"{k}_{i:05d}.png", "subfolder": "s"} for i in range(count)]}
        return {"outputs": outputs}

    def view(self, filename, subfolder="", type_="output"):
        p = self.tmp / "f.png"
        if not p.exists():
            Image.new("RGB", (64, 48), (90, 60, 30)).save(p)
        return p.read_bytes()


def make_wav(path, seconds, rate=22050, value=3000):
    write_wav(path, np.full(int(rate * seconds), value, np.int16), rate)
    return path


def test_generate_dialog_end_to_end(tmp_path):
    img = tmp_path / "zwei.png"
    Image.new("RGB", (100, 60), (10, 20, 30)).save(img)
    w1, w2 = make_wav(tmp_path / "a.wav", 1.5), make_wav(tmp_path / "b.wav", 2.0, value=-3000)
    fake = FakeComfy(tmp_path)
    eng = InfiniteTalkEngine(MODELS, fake)
    prog, parts = [], []
    out = eng.generate_dialog(img, [(1, w1), (2, w2)], VideoSettings(prompt="p", width=832, height=480, steps=6,
                                                                       output_fps=25), tmp_path / "w",
                              lambda f, t: prog.append((f, t)), lambda i, f: parts.append((i, f)), left_speaker=2)
    assert video_duration(out) == pytest.approx(3.5, abs=0.1) and fake.freed and prog[-1][0] == 1.0
    assert any("Sprecher 2" in t for _, t in prog) and (1, 1.0) in parts and (0, 1.0) in parts
    # Sprecher 1 steht rechts: seine Maske ist die rechte Hälfte
    talks = [n for n in fake.graph.values() if n["class_type"] == NODE]
    m1 = fake.graph[talks[0]["inputs"]["mode.mask_1"][0]]["inputs"]["image"]
    mask = np.array(Image.open(__import__("io").BytesIO(fake.uploads[m1])))[..., 0]
    assert mask[:, -1].min() == 255 and mask[:, 0].max() == 0
    # Ton je Abschnitt: im zweiten spricht Sprecher 2 (negative Werte), 16 kHz
    enc = fake.graph[talks[1]["inputs"]["audio_encoder_output_1"][0]]
    a1 = fake.graph[enc["inputs"]["audio"][0]]["inputs"]["audio"]
    (tmp_path / "x.wav").write_bytes(fake.uploads[a1])
    samples, rate = read_wav(tmp_path / "x.wav")
    assert rate == 16000 and samples.min() < -2000 and samples.max() <= 0


def test_generate_dialog_needs_new_comfy(tmp_path):
    eng = InfiniteTalkEngine(MODELS, FakeComfy(tmp_path, has=False))
    with pytest.raises(RuntimeError, match="aktualisieren"):
        eng.generate_dialog(tmp_path / "x.png", [], VideoSettings(prompt="p"), tmp_path)


class FakeIT(LogVideo):
    name = "infinitetalk"
    fps = 25

    def steps_for(self, q): return 6

    def generate_dialog(self, image, parts, settings, work_dir, progress=None, part_progress=None, left_speaker=1,
                        split=0.5):
        self.dialog = (image.name, [(s, round(wav_duration(w), 2)) for s, w in parts], settings, left_speaker)
        for i in range(len(parts)):
            part_progress(i, 1.0)
        progress(0.5, "Abschnitt 1/1")
        total = sum(wav_duration(w) for _, w in parts)
        out = work_dir / "it_silent.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=25",
                        "-t", f"{total:.3f}", "-pix_fmt", "yuv420p", str(out)], check=True)
        return out


def test_pipeline_shared_layout(tmp_path):
    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    LogTTS.log = []
    it, s2v = FakeIT(), LogVideo()
    voices = {"fake": [Voice("fake/anna", "fake", "anna"), Voice("fake/bert", "fake", "bert")]}
    p = Pipeline(cfg, {"fake": LogTTS()}, voices, {"wan_s2v": s2v, "infinitetalk": it})
    img = tmp_path / "zwei.png"
    Image.new("RGB", (64, 64)).save(img)
    req = JobRequest(img, "", "fake/anna", 1.0, 0.3, "none", "p", "480p quer", "fast", 5, profile="komoedie",
                     name="sketch", voice2_id="fake/bert", dialog=[(1, "a" * 20), (2, "b" * 10)], layout="shared",
                     left_speaker=2, fps=16)
    tracker = SegmentProgress()
    run_dir, info = p.run_segments(req, None, tracker)
    name, parts, settings, left = it.dialog
    assert name == "zwei.png" and left == 2 and s2v.calls == []
    assert parts == [(1, 2.3), (2, 1.0)] and settings.steps == 6 and settings.width == 832 and settings.seed == 5
    assert settings.output_fps == 25  # „16 fps“ = nativ, bei InfiniteTalk also 25
    assert [x["state"] for x in tracker.items] == ["fertig", "fertig"]
    saved = json.loads((run_dir / "settings.json").read_text())
    assert saved["layout"] == "shared" and saved["engine"] == "infinitetalk" and saved["audio_seconds"] == 3.3
    assert (run_dir / "sketch.mp4").exists() and video_duration(run_dir / "sketch.mp4") == pytest.approx(3.3, abs=0.1)
    with pytest.raises(ValueError, match="480p"):
        p.run_segments(JobRequest(**{**req.__dict__, "resolution": "720p quer"}))
