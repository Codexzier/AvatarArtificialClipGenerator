"""Zuletzt verwendete Einstellungen der Oberfläche (.work/last_settings.json, nicht im Repo)."""
import json
import shutil
from pathlib import Path


class SettingsStore:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save(self, values: dict) -> None:
        """Übernimmt die Werte (ergänzt vorhandene) und schreibt die Datei atomar."""
        data = {**self.load(), **values}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def keep_image(self, src: str | None, name: str = "last_image") -> str | None:
        """Kopiert das Eingabebild an einen festen Ort, weil Gradios Upload-Dateien einen Neustart nicht überleben."""
        if not src or not Path(src).is_file():
            return None
        src = Path(src)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        target = self.path.with_name(name + (src.suffix.lower() or ".png"))
        if src.resolve() != target.resolve():
            for old in self.path.parent.glob(f"{name}.*"):
                old.unlink(missing_ok=True)
            shutil.copy2(src, target)
        return str(target)


def pick(stored: dict, key: str, default, allowed=None, lo=None, hi=None):
    """Gespeicherten Wert nehmen, wenn er noch gültig ist, sonst den Standard."""
    if key not in stored or stored[key] is None:
        return default
    value = stored[key]
    if allowed is not None and value not in allowed:
        return default
    if lo is not None or hi is not None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            return default
    return value
