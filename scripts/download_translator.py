#!/usr/bin/env python3
"""Lädt das Übersetzungsmodell Deutsch -> Englisch (Argos Translate, CTranslate2, CPU). Ohne --yes nur Anzeige."""
import argparse
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_config, resolve_path

KEEP = ("model/", "sentencepiece.model", "metadata.json", "README.md")


def install_archive(archive: Path, target: Path) -> None:
    """Entpackt nur Modell, Tokenizer und Metadaten (keine stanza-Daten, nichts außerhalb des Zielordners)."""
    with zipfile.ZipFile(archive) as z:
        target.mkdir(parents=True, exist_ok=True)
        for info in z.infolist():
            rel = info.filename.split("/", 1)[1] if "/" in info.filename else ""
            if not rel or info.is_dir() or not rel.startswith(KEEP) or ".." in Path(rel).parts:
                continue
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yes", action="store_true", help="herunterladen und installieren")
    p.add_argument("--file", type=Path, help="bereits heruntergeladene .argosmodel-Datei installieren")
    a = p.parse_args()
    cfg = load_config()["translate"]
    url, target = cfg["url"], resolve_path(cfg["model_dir"])
    if (target / "model" / "model.bin").exists():
        print("Übersetzer bereits installiert:", target)
        return
    if a.file:
        install_archive(a.file, target)
        print("Fertig:", target)
        return
    manual = (f"Der Server erlaubt den direkten Download nicht. Bitte die Datei im Browser laden:\n  {url}\n"
              "und dann installieren mit:\n  python scripts/download_translator.py --file <Pfad zur .argosmodel-Datei>")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            size = int(r.headers.get("Content-Length", 0))
    except urllib.error.HTTPError as e:
        print(f"HTTP-Fehler {e.code}.\n{manual}")
        return
    print(f"  {url.rsplit('/', 1)[-1]}  {size / 1e6:.1f} MB  (Argos Translate, Lizenz siehe README im Paket)")
    if not a.yes:
        print("Zum Herunterladen mit --yes erneut starten.")
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.argosmodel"
        try:
            with urllib.request.urlopen(url) as r, open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
        except urllib.error.HTTPError as e:
            print(f"HTTP-Fehler {e.code}.\n{manual}")
            return
        install_archive(archive, target)
    print("Fertig:", target)


if __name__ == "__main__":
    main()
