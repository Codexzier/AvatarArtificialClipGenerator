import io
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.templates_store import TemplateStore
from app.translate import Translator

BUILTIN = {"Person spricht ruhig": "A person speaks calmly."}


def test_store_save_override_delete(tmp_path):
    st = TemplateStore(BUILTIN, tmp_path / "data" / "v.json")
    assert st.titles() == ["Person spricht ruhig"] and not st.is_user("Person spricht ruhig")
    st.save(" Kommandantin ", "Sie blickt ernst.", " She looks serious. ")
    assert st.titles() == ["Person spricht ruhig", "Kommandantin"] and st.all()["Kommandantin"] == "She looks serious."
    assert st.german("Kommandantin") == "Sie blickt ernst."
    st.save("Kommandantin", "neu", "New text.")  # gleicher Titel ersetzt
    assert st.all()["Kommandantin"] == "New text." and len(st.user()) == 1
    assert not st.delete("Person spricht ruhig") and st.delete("Kommandantin") and st.titles() == ["Person spricht ruhig"]
    with pytest.raises(ValueError):
        st.save("", "x", "y")
    with pytest.raises(ValueError):
        st.save("Titel", "x", "  ")
    (tmp_path / "data" / "v.json").write_text("{kaputt")
    assert st.user() == {} and st.titles() == ["Person spricht ruhig"]


def test_translator_splits_sentences_and_lines(tmp_path):
    t = Translator(tmp_path)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.bin").write_bytes(b"x")
    (tmp_path / "sentencepiece.model").write_bytes(b"x")
    seen = []
    t._sp = SimpleNamespace(encode=lambda s, out_type=str: [s], decode=lambda toks: toks[0].upper())
    t._tr = SimpleNamespace(translate_batch=lambda batch, beam_size=4: (
        seen.append([b[0] for b in batch]) or [SimpleNamespace(hypotheses=[b]) for b in batch]))
    assert t.translate("Eins. Zwei!\n\nDrei") == "EINS. ZWEI!\n\nDREI"
    assert seen == [["Eins.", "Zwei!"], ["Drei"]]


def test_translator_not_installed(tmp_path):
    with pytest.raises(RuntimeError, match="download_translator"):
        Translator(tmp_path / "fehlt").translate("Hallo")


@pytest.mark.skipif(not os.environ.get("AVATARGEN_TRANSLATE_MODEL"), reason="echtes Modell nicht angegeben")
def test_real_model_translates():
    t = Translator(Path(os.environ["AVATARGEN_TRANSLATE_MODEL"]))
    out = t.translate("Ein Roboter spricht und nickt leicht mit dem Kopf.")
    assert "robot" in out.lower() and "nod" in out.lower()


def test_download_extracts_only_needed_files(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import download_translator as dt

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in ("pkg/model/model.bin", "pkg/model/config.json", "pkg/sentencepiece.model", "pkg/metadata.json",
                     "pkg/stanza/resources.json", "pkg/../../boese.txt", "pkg/extra.py"):
            z.writestr(name, "x")
    archive = tmp_path / "m.argosmodel"
    archive.write_bytes(buf.getvalue())
    target = tmp_path / "ziel"

    class Resp(io.BytesIO):
        headers = {"Content-Length": str(len(buf.getvalue()))}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(dt.urllib.request, "urlopen", lambda req: Resp(buf.getvalue()))
    monkeypatch.setattr(dt, "load_config", lambda: {"translate": {"url": "https://x/m.argosmodel", "model_dir": str(target)}})
    monkeypatch.setattr(sys, "argv", ["x", "--yes"])
    dt.main()
    files = sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file())
    assert files == ["metadata.json", "model/config.json", "model/model.bin", "sentencepiece.model"]
    assert not (tmp_path / "boese.txt").exists()


def test_install_from_local_file(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import download_translator as dt

    archive = tmp_path / "m.argosmodel"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("pkg/model/model.bin", "pkg/sentencepiece.model", "pkg/stanza/x.json"):
            z.writestr(name, "x")
    target = tmp_path / "ziel"
    monkeypatch.setattr(dt, "load_config", lambda: {"translate": {"url": "https://x/m", "model_dir": str(target)}})
    monkeypatch.setattr(sys, "argv", ["x", "--file", str(archive)])
    dt.main()
    assert (target / "model" / "model.bin").exists() and not (target / "stanza").exists()
