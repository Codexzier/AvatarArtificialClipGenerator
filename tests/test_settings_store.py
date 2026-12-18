from PIL import Image

from app.settings_store import SettingsStore, pick


def test_roundtrip_merge_and_broken_file(tmp_path):
    store = SettingsStore(tmp_path / "neu" / "last_settings.json")  # Ordner existiert noch nicht
    assert store.load() == {}
    store.save({"voice": "piper/a", "speed": 1.1})
    store.save({"speed": 1.3})
    assert store.load() == {"voice": "piper/a", "speed": 1.3}
    store.path.write_text("{kaputt")
    assert store.load() == {}


def test_keep_image_copies_and_replaces(tmp_path):
    store = SettingsStore(tmp_path / "work" / "last_settings.json")  # Ordner existiert noch nicht
    a, b = tmp_path / "a.png", tmp_path / "b.jpg"
    Image.new("RGB", (8, 8)).save(a)
    Image.new("RGB", (8, 8)).save(b)
    first = store.keep_image(str(a))
    assert first.endswith("last_image.png")
    second = store.keep_image(str(b))
    assert second.endswith("last_image.jpg") and not (tmp_path / "work" / "last_image.png").exists()
    assert store.keep_image(second) == second  # schon gesichert
    assert store.keep_image(None) is None and store.keep_image(str(tmp_path / "fehlt.png")) is None


def test_pick_validates():
    s = {"voice": "piper/weg", "quality": "normal", "speed": 9, "seed": "abc", "text": None}
    assert pick(s, "voice", "piper/x", ["piper/x"]) == "piper/x"  # gelöschte Stimme -> Standard
    assert pick(s, "quality", "fast", ["fast", "normal"]) == "normal"
    assert pick(s, "speed", 1.0, lo=0.6, hi=1.6) == 1.0
    assert pick(s, "seed", 0, lo=0) == 0
    assert pick(s, "text", "") == "" and pick(s, "fehlt", 5) == 5


def test_ui_starts_with_stored_values(tmp_path):
    import json
    from app.config import load_config
    from app.jobs import Pipeline
    from app.tts.base import Voice
    from app.ui import build_ui
    from test_batch import LogTTS, LogVideo

    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "work_dir": str(tmp_path / "w"), "outputs_dir": str(tmp_path / "o")}
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "last_settings.json").write_text(json.dumps(
        {"profile": "nachrichtensprecher", "text": "Hallo.\n\nTschüss.", "quality": "normal", "fps": 24,
         "voice": "fake/weg", "speed": 1.2, "random_seed": False, "seed": 42, "transition": "crossfade"}))
    p = Pipeline(cfg, {"fake": LogTTS()}, {"fake": [Voice("fake/v", "fake", "v")]}, {"wan_s2v": LogVideo()})
    demo = build_ui(p)
    values = {}
    for b in demo.blocks.values():  # erstes Vorkommen je Beschriftung (Tab „Erstellen“ kommt zuerst)
        values.setdefault(getattr(b, "label", None), getattr(b, "value", None))
    assert values["Profil"] == "nachrichtensprecher" and values["Qualität"] == "normal" and values["Bildrate"] == 24
    assert values["Stimme"] == "fake/v"  # unbekannte Stimme -> erste vorhandene
    assert values["Tempo"] == 1.2 and values["Seed"] == 42 and values["Zufälliger Seed"] is False
    assert values["Übergang zwischen Absätzen"] == "crossfade"
