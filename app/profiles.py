"""Ausgabeprofile: "individuell" (frei) oder festes Zielformat, z. B. Avatar Mondschürfer."""
import re
from pathlib import Path

from app.config import resolve_path

INDIVIDUAL = "individuell"
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"})


def profile_choices(cfg: dict) -> list[tuple[str, str]]:
    return [("Individuell", INDIVIDUAL)] + [(p["label"], key) for key, p in cfg.get("profiles", {}).items()]


def get_profile(cfg: dict, key: str) -> dict | None:
    """Profil mit aufgelöster Auflösung (size) oder None bei 'individuell'."""
    if key == INDIVIDUAL or key not in cfg.get("profiles", {}):
        return None
    p = dict(cfg["profiles"][key])
    if "resolution" in p:
        p["size"] = cfg["video"]["resolutions"][p["resolution"]]
    return p


def is_export(p: dict | None) -> bool:
    """Profil mit festem Zielformat und Export (z. B. Avatar Mondschürfer)."""
    return bool(p) and "export_dir" in p


def is_news(p: dict | None) -> bool:
    """Profil „Nachrichtensprecher“: längerer Text, Absatz für Absatz erzeugt und zusammengeschnitten."""
    return bool(p) and p.get("mode") == "segments"


def is_dialog(p: dict | None) -> bool:
    """Profil „Komödie“: Dialog zweier Figuren, Zeile für Zeile erzeugt und zusammengeschnitten."""
    return bool(p) and p.get("mode") == "dialog"


def is_segments(p: dict | None) -> bool:
    """Mehrteilige Profile (Absätze oder Dialogzeilen), die Teil für Teil erzeugt und zusammengeschnitten werden."""
    return bool(p) and p.get("mode") in ("segments", "dialog")


def is_v2v(p: dict | None) -> bool:
    """Profil „Entwurfs Video zu Video“: nur die Video→Video-Bedienung."""
    return bool(p) and p.get("mode") == "v2v"


def split_paragraphs(text: str) -> list[str]:
    """Absätze = durch Leerzeilen getrennte Blöcke; Zeilenumbrüche innerhalb eines Absatzes werden zu Leerzeichen."""
    blocks = re.split(r"\n\s*\n", (text or "").strip())
    return [" ".join(line.strip() for line in b.splitlines() if line.strip()) for b in blocks if b.strip()]


def clip_id(name: str, default: str = "clip") -> str:
    """Clip-ID als Dateiname: nur a-z, 0-9, _ und -, z. B. clip_capsules_start."""
    name = re.sub(r"\.(mp4|mpg|wav)$", "", (name or "").strip(), flags=re.I).translate(_UMLAUTS)
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")
    return name[:80] or default


def export_path(p: dict, name: str, export_dir: str | None = None) -> Path:
    return resolve_path(export_dir or p["export_dir"]) / f"{clip_id(name)}.mpg"
