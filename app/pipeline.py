"""Schritte 1-3 der Pipeline: Text -> TTS -> Längenprüfung -> Effekt."""
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.audio import EFFECTS, apply_effect, prepend_silence, read_wav, silence, wav_duration, write_wav
from app.text_markup import split_pauses
from app.tts.base import TTSEngine, TTSSettings, Voice


class AudioTooLongError(Exception):
    pass


@dataclass
class AudioResult:
    path: Path
    duration: float


def estimate_seconds(text: str, chars_per_second: float) -> float:
    return len(text) / chars_per_second


def synthesize_with_pauses(text: str, engine: TTSEngine, voice: Voice, settings: TTSSettings,
                           out: Path) -> Path:
    """Wie engine.synthesize, aber mit Pausenmarkierungen [pause 1s] im Text."""
    parts = split_pauses(text)
    if len(parts) == 1:
        return engine.synthesize(text, voice, settings, out)
    pieces, rate = [], None  # ("ton", Datei) oder ("pause", Sekunden)
    for i, (chunk, pause) in enumerate(parts):
        if chunk:
            pieces.append(("ton", engine.synthesize(chunk, voice, settings, out.with_name(f"{out.stem}_p{i}.wav"))))
        if pause:
            pieces.append(("pause", pause))
    sounds = [read_wav(p) for kind, p in pieces if kind == "ton"]
    if not sounds:
        raise ValueError("Der Text ist leer.")
    rate = sounds[0][1]
    it = iter(sounds)
    arrays = [next(it)[0] if kind == "ton" else silence(rate, value) for kind, value in pieces]
    write_wav(out, np.concatenate(arrays), rate)
    for kind, p in pieces:
        if kind == "ton":
            p.unlink(missing_ok=True)
    return out


def make_audio(text: str, engine: TTSEngine, voice: Voice, settings: TTSSettings,
               effect: str, work_dir: Path, max_seconds: float, lead_in: float = 0.0) -> AudioResult:
    """Erzeugt das WAV (mit Pausenmarkierungen und Vorlauf). Über max_seconds -> AudioTooLongError (kein Videojob)."""
    if effect not in EFFECTS:
        raise ValueError(f"Unbekannter Effekt: {effect}")
    work_dir.mkdir(parents=True, exist_ok=True)
    stamp = uuid.uuid4().hex[:10]
    raw = synthesize_with_pauses(text, engine, voice, settings, work_dir / f"tts_{stamp}.wav")
    path = apply_effect(raw, work_dir / f"audio_{stamp}.wav", effect)
    if lead_in > 0:  # Stille vor dem Sprechen; nach dem Effekt, damit Hall o. Ä. sie nicht füllt
        path = prepend_silence(path, work_dir / f"audio_{stamp}_v.wav", lead_in)
    duration = wav_duration(path)
    if duration > max_seconds:
        raise AudioTooLongError(
            f"Das Audio ist {duration:.1f} s lang (inklusive {lead_in:g} s Vorlauf), erlaubt sind {max_seconds:g} s. "
            "Bitte den Text kürzen oder das Sprechtempo erhöhen." if lead_in > 0 else
            f"Das Audio ist {duration:.1f} s lang, erlaubt sind {max_seconds:g} s. "
            "Bitte den Text kürzen oder das Sprechtempo erhöhen."
        )
    return AudioResult(path, duration)
