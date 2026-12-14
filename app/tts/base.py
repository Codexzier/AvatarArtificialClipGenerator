from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Voice:
    id: str        # eindeutig, z. B. "piper/de_DE-thorsten-high"
    engine: str    # z. B. "piper"
    label: str     # Anzeigename
    path: Path | None = None


@dataclass
class TTSSettings:
    speed: float = 1.0           # >1 schneller
    sentence_pause: float = 0.3  # Sekunden zwischen Sätzen
    expressiveness: float = 0.5  # Chatterbox: Ausdruck/Emotion (exaggeration), Piper ignoriert es
    cfg_weight: float = 0.5      # Chatterbox: Stimmführung (niedriger = ruhiger, langsamer)


class TTSEngine(ABC):
    name: str
    status = None  # optional: Funktion(text) für Statusmeldungen, z. B. "Lade Modell …"

    def _say(self, message: str) -> None:
        if self.status:
            self.status(message)

    @abstractmethod
    def list_voices(self, voices_dir: Path) -> list[Voice]:
        """Findet installierte Stimmen unter voices_dir/<engine>/."""

    def release(self) -> None:
        """Gibt Speicher (z. B. VRAM) frei; vor jedem Videojob aufgerufen."""

    @abstractmethod
    def synthesize(self, text: str, voice: Voice, settings: TTSSettings, out_path: Path) -> Path:
        """Erzeugt eine mono-WAV unter out_path und gibt den Pfad zurück."""
