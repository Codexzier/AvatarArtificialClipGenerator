"""Chatterbox Multilingual (Resemble AI, MIT): natürlich klingende Stimmen, Stimmklon aus 5-15 s Referenz-Audio.

Läuft auf der GPU in einem eigenen Prozess (.venv-chatterbox, siehe scripts/install_chatterbox.sh). Der Prozess
bleibt für weiteres Probehören geladen und wird vor jedem Videojob beendet, damit ComfyUI den VRAM bekommt.
"""
import atexit
import json
import subprocess
import threading
from pathlib import Path

import numpy as np

from app.audio import _ffmpeg, silence, write_wav
from app.config import ROOT, resolve_path
from app.tts.base import TTSEngine, TTSSettings, Voice
from app.tts.piper_engine import split_sentences

WORKER = Path(__file__).with_name("chatterbox_worker.py")
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
BUILTIN = "eingebaut"


class ChatterboxEngine(TTSEngine):
    name = "chatterbox"

    def __init__(self, cfg: dict, python: Path | None = None, worker: Path | None = None):
        c = cfg["tts"].get("chatterbox", {})
        self.python = python or resolve_path(c.get("python", ".venv-chatterbox/bin/python"))
        self.worker = worker or WORKER
        self.models = resolve_path(c.get("models_dir", "models/chatterbox"))
        self.model = c.get("model", "v3")
        self.language = c.get("language", "de")
        self.start_timeout = c.get("start_timeout", 300)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        atexit.register(self.release)

    def installed(self) -> bool:
        return self.python.exists() and (self.models / "s3gen.pt").exists()

    def list_voices(self, voices_dir: Path) -> list[Voice]:
        if not self.installed():
            return []
        voices = [Voice(f"{self.name}/{BUILTIN}", self.name, "Standardstimme (englischer Sprecher)", None)]
        folder = voices_dir / self.name
        if folder.is_dir():
            voices += [Voice(f"{self.name}/{f.stem}", self.name, f.stem, f)
                       for f in sorted(folder.iterdir()) if f.suffix.lower() in AUDIO_EXT]
        return voices

    # --- Hilfsprozess -------------------------------------------------------------------------
    def _start(self) -> subprocess.Popen:
        if self._proc and self._proc.poll() is None:
            return self._proc
        if not self.python.exists():
            raise RuntimeError("Chatterbox ist nicht installiert (scripts/install_chatterbox.sh).")
        self._say("Lade Chatterbox-Modell auf die GPU … (beim ersten Mal bis zu einer Minute)")
        self._proc = subprocess.Popen(
            [str(self.python), "-I", str(self.worker), "--models", str(self.models), "--model", self.model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        hello = self._read(self.start_timeout)
        if not hello.get("ready"):
            self.release()
            raise RuntimeError(f"Chatterbox konnte nicht starten: {hello.get('error', 'unbekannter Fehler')}")
        self._say(f"Chatterbox-Modell geladen ({hello.get('device', '?')})")
        return self._proc

    def _read(self, timeout: float) -> dict:
        result = {}

        def reader():
            result["line"] = self._proc.stdout.readline()

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(timeout)
        line = result.get("line")
        if not line:
            self.release()
            raise RuntimeError("Chatterbox antwortet nicht (Zeitüberschreitung oder Absturz).")
        return json.loads(line)

    def _request(self, **req) -> dict:
        proc = self._start()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        resp = self._read(600)
        if not resp.get("ok"):
            raise RuntimeError(f"Chatterbox-Fehler: {resp.get('error')}")
        return resp

    def release(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.stdin.close()
                proc.wait(timeout=20)
            except Exception:
                proc.kill()

    # --- Synthese -----------------------------------------------------------------------------
    def synthesize(self, text: str, voice: Voice, settings: TTSSettings, out_path: Path) -> Path:
        sentences = split_sentences(text)
        if not sentences:
            raise ValueError("Der Text ist leer.")
        parts, rate = [], None
        with self._lock:
            self._start()  # lädt das Modell bei Bedarf (mit Statusmeldung)
            for i, sentence in enumerate(sentences):
                self._say(f"Chatterbox spricht Satz {i + 1}/{len(sentences)}")
                part = out_path.with_name(f"{out_path.stem}_s{i}.wav")
                resp = self._request(text=sentence, out=str(part), ref=str(voice.path) if voice.path else None,
                                     language=self.language, exaggeration=settings.expressiveness,
                                     cfg_weight=settings.cfg_weight)
                mono = part.with_name(part.stem + "_m.wav")
                _ffmpeg(["-i", str(part), "-ac", "1", "-c:a", "pcm_s16le", str(mono)])
                rate = resp["sr"]
                parts.append(np.frombuffer(_pcm(mono), dtype="<i2"))
                if i < len(sentences) - 1:
                    parts.append(silence(rate, settings.sentence_pause))
                part.unlink(missing_ok=True)
                mono.unlink(missing_ok=True)
        joined = out_path.with_name(out_path.stem + "_raw.wav") if settings.speed != 1.0 else out_path
        write_wav(joined, np.concatenate(parts), rate)
        if settings.speed != 1.0:  # Chatterbox hat keinen Tempo-Parameter: Tonhöhe bleibt bei atempo erhalten
            _ffmpeg(["-i", str(joined), "-af", f"atempo={min(max(settings.speed, 0.5), 2.0):.3f}",
                     "-c:a", "pcm_s16le", str(out_path)])
            joined.unlink(missing_ok=True)
        return out_path


def _pcm(wav: Path) -> bytes:
    import wave
    with wave.open(str(wav), "rb") as w:
        return w.readframes(w.getnframes())


def add_reference_voice(src: Path, name: str, voices_dir: Path, max_seconds: float = 15) -> Path:
    """Referenz-Audio als neue Chatterbox-Stimme speichern (mono, 24 kHz, auf max_seconds gekürzt)."""
    from app.storage import safe_name

    target = voices_dir / ChatterboxEngine.name / f"{safe_name(name, 'stimme')}.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg(["-i", str(src), "-t", f"{max_seconds}", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(target)])
    return target
