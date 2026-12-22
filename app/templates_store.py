"""Bewegungs-Vorlagen: eingebaute aus config.yaml plus eigene (data/bewegungsvorlagen.json, nicht im Repo)."""
import json
from pathlib import Path


class TemplateStore:
    def __init__(self, builtin: dict[str, str], path: Path):
        self.builtin, self.path = dict(builtin), path

    def user(self) -> dict[str, dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {t["title"]: t for t in data if t.get("title") and t.get("prompt")}
        except (OSError, ValueError, TypeError, KeyError):
            return {}

    def all(self) -> dict[str, str]:
        """Titel -> (englischer) Prompt; eigene Vorlagen überschreiben gleichnamige eingebaute."""
        return {**self.builtin, **{title: t["prompt"] for title, t in self.user().items()}}

    def titles(self) -> list[str]:
        return list(self.all())

    def is_user(self, title: str) -> bool:
        return title in self.user()

    def german(self, title: str) -> str:
        return self.user().get(title, {}).get("text_de", "")

    def save(self, title: str, text_de: str, prompt: str) -> None:
        title, prompt = (title or "").strip(), (prompt or "").strip()
        if not title:
            raise ValueError("Bitte einen Titel für die Vorlage eingeben.")
        if not prompt:
            raise ValueError("Bitte einen Prompt eingeben oder den Text übersetzen lassen.")
        data = {t: v for t, v in self.user().items() if t != title}
        data[title] = {"title": title, "text_de": (text_de or "").strip(), "prompt": prompt}
        self._write(list(data.values()))

    def delete(self, title: str) -> bool:
        data = self.user()
        if title not in data:
            return False
        del data[title]
        self._write(list(data.values()))
        return True

    def _write(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
