"""Lokale Übersetzung Deutsch -> Englisch für Bewegungs-Prompts (Argos-Translate-Modell, CTranslate2, nur CPU).

Ohne PyTorch: nur ctranslate2 + sentencepiece. Modell laden: python scripts/download_translator.py
"""
import re
import threading
from pathlib import Path

_SENTENCES = re.compile(r"(?<=[.!?;])\s+")


class Translator:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._tr = self._sp = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return (self.model_dir / "model" / "model.bin").exists() and (self.model_dir / "sentencepiece.model").exists()

    def _load(self):
        if self._tr is None:
            import ctranslate2
            import sentencepiece

            self._tr = ctranslate2.Translator(str(self.model_dir / "model"), device="cpu")
            self._sp = sentencepiece.SentencePieceProcessor(model_file=str(self.model_dir / "sentencepiece.model"))

    def translate(self, text: str) -> str:
        """Übersetzt Satz für Satz; Zeilenumbrüche bleiben erhalten."""
        if not self.available():
            raise RuntimeError("Übersetzer nicht installiert: python scripts/download_translator.py --yes")
        with self._lock:
            self._load()
            out_lines = []
            for line in (text or "").splitlines():
                sentences = [s for s in _SENTENCES.split(line.strip()) if s]
                if not sentences:
                    out_lines.append("")
                    continue
                batch = [self._sp.encode(s, out_type=str) for s in sentences]
                results = self._tr.translate_batch(batch, beam_size=4)
                out_lines.append(" ".join(self._sp.decode(r.hypotheses[0]) for r in results))
            return "\n".join(out_lines).strip()
