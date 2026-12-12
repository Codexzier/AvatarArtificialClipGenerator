"""Pipeline für die Oberfläche: Text -> Audio -> Video -> Muxen -> Speichern."""
import dataclasses
import random
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from app.audio import trim_audio, wav_duration
from app.config import resolve_path
from app.engines.base import VideoEngine, VideoSettings
from app.pipeline import AudioResult, make_audio
from app.storage import safe_name, save_run
from app.tts.base import TTSEngine, TTSSettings, Voice
from app.profiles import clip_id, export_path, get_profile
from app.video_post import export_mpeg, mux_audio


@dataclass
class JobRequest:
    image: Path
    text: str
    voice_id: str
    speed: float
    pause: float
    effect: str
    prompt: str
    resolution: str
    quality: str
    seed: int | None = None
    engine: str = "wan_s2v"
    fps: int = 16           # Ausgabe-Bildrate (16 = nativ, 24 = interpoliert)
    name: str = "video"     # Zieldateiname ohne Endung (Profil: Clip-ID)
    profile: str = "individuell"
    export_dir: str | None = None   # Profil: Zielordner der .mpg-Datei
    overwrite: bool = False         # Profil: vorhandene Datei im Zielordner überschreiben
    expressiveness: float = 0.5     # Chatterbox: Ausdruck
    cfg_weight: float = 0.5         # Chatterbox: Stimmführung


def suggest_resolution(image: Path, resolutions: dict) -> str:
    """Schlägt anhand des Bildseitenverhältnisses eine 480p-Auflösung vor."""
    with Image.open(image) as im:
        ratio = im.width / im.height
    name = "480p quer" if ratio > 1.2 else "480p hoch" if ratio < 0.83 else "quadratisch"
    return name if name in resolutions else next(iter(resolutions))


class Pipeline:
    def __init__(self, cfg: dict, tts_engines: dict[str, TTSEngine], voices: dict[str, list[Voice]],
                 video_engines: dict[str, VideoEngine]):
        self.cfg, self.tts, self.video_engines = cfg, tts_engines, video_engines
        self.voices = {v.id: v for vs in voices.values() for v in vs}
        self.work = resolve_path(cfg["paths"]["work_dir"])
        self.outputs = resolve_path(cfg["paths"]["outputs_dir"])
        self._active: VideoEngine | None = None
        self._lock = threading.Lock()  # immer nur ein Videojob

    def _voice(self, voice_id: str) -> Voice:
        if voice_id not in self.voices:
            raise ValueError("Bitte eine Stimme auswählen (keine installiert? scripts/download_piper_voices.py).")
        return self.voices[voice_id]

    def refresh_voices(self) -> None:
        """Stimmen neu einlesen (z. B. nach dem Speichern einer neuen Referenzstimme)."""
        from app.tts.registry import discover_voices

        found = discover_voices(self.tts, resolve_path(self.cfg["paths"]["voices_dir"]))
        self.voices = {v.id: v for vs in found.values() for v in vs}

    def release_tts(self) -> None:
        """TTS-Speicher freigeben (Chatterbox belegt VRAM), bevor das Videomodell lädt."""
        for engine in self.tts.values():
            engine.release()

    def preview_audio(self, text: str, voice_id: str, speed: float, pause: float, effect: str,
                      profile: str = "individuell", expressiveness: float = 0.5,
                      cfg_weight: float = 0.5) -> AudioResult:
        v = self._voice(voice_id)
        limit = self.cfg["limits"]["max_audio_seconds"]
        prof = get_profile(self.cfg, profile)
        if prof:
            limit = min(limit, prof["max_seconds"])
        return make_audio(text, self.tts[v.engine], v, TTSSettings(speed, pause, expressiveness, cfg_weight), effect,
                          self.work, limit)

    def check_target(self, req: JobRequest) -> Path | None:
        """Profil: Zieldatei bestimmen; vorhandene Dateien werden nicht stillschweigend überschrieben."""
        prof = get_profile(self.cfg, req.profile)
        if not prof:
            return None
        if not clip_id(req.name, "") :
            raise ValueError("Bitte eine Clip-ID eingeben (z. B. clip_capsules_start).")
        target = export_path(prof, req.name, req.export_dir)
        if target.exists() and not req.overwrite:
            raise FileExistsError(f"{target.name} existiert bereits im Zielordner (Überschreiben aktivieren oder andere Clip-ID).")
        return target

    def cancel(self) -> None:
        if self._active:
            self._active.cancel()

    def prepare_audio(self, req: JobRequest) -> AudioResult:
        """Sprache erzeugen (CPU); in der Vorschau-Stufe auf die Testlänge gekürzt."""
        audio = self.preview_audio(req.text, req.voice_id, req.speed, req.pause, req.effect, req.profile,
                                   req.expressiveness, req.cfg_weight)
        limit = self.cfg["video"]["quality"][req.quality].get("max_seconds")
        if limit and audio.duration > limit:
            return AudioResult(trim_audio(audio.path, audio.path.with_name(audio.path.stem + "_trim.wav"), limit), limit)
        return audio

    def render(self, req: JobRequest, wav: Path, progress=None, keep_models: bool = False) -> tuple[Path, dict]:
        """Video zu fertigem Audio erzeugen, Ton muxen, speichern. Gibt (Ergebnisordner, settings) zurück."""
        report = progress or (lambda f, t: None)
        self.release_tts()  # VRAM für das Videomodell freimachen
        v = self.cfg["video"]
        q = v["quality"][req.quality]
        prof = get_profile(self.cfg, req.profile)
        if prof:  # das Profil bestimmt Auflösung und Bildrate
            req = dataclasses.replace(req, resolution=prof["resolution"], fps=prof["fps"])
        w, h = v["resolutions"][req.resolution]
        seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
        settings = VideoSettings(prompt=req.prompt, width=w, height=h, steps=q["steps"], cfg=q["cfg"],
                                 use_lora=q["lora"], seed=seed, quality=req.quality, output_fps=req.fps)
        engine = self.video_engines[req.engine]
        engine.keep_models = keep_models
        self._active = engine
        try:
            silent = engine.generate(req.image, wav, settings, self.work, lambda f, t: report(f, t))
        finally:
            self._active = None
        report(0.98, "Füge Ton hinzu")
        final = mux_audio(silent, wav, self.work / silent.name.replace("_silent", ""))
        exported = None
        info = {**asdict(req), "image": req.image.name, "motion_prompt": req.prompt, "seed": seed,
                "steps": q["steps"], "cfg": q["cfg"], "lora": q["lora"], "width": w, "height": h,
                "fps": req.fps, "audio_seconds": round(wav_duration(wav), 2), "voice": req.voice_id,
                "filename": f"{safe_name(req.name)}.mp4", "models": self.cfg["engines"].get(req.engine, {})}
        if prof:
            target = self.check_target(dataclasses.replace(req, overwrite=True))
            exported = export_mpeg(silent, wav, target, prof)
            info["export"] = str(exported)
        run_dir = save_run(self.outputs, final, wav, req.image, info, req.name)
        report(1.0, "Fertig")
        return run_dir, info

    def run(self, req: JobRequest, progress=None) -> tuple[Path, dict]:
        """Einzeljob: Audio + Video. Fehler als Exceptions mit verständlicher Meldung."""
        report = progress or (lambda f, t: None)
        with self._lock:
            self.check_target(req)  # vor der Berechnung: Clip-ID und Zieldatei prüfen
            report(0.0, "Erzeuge Audio")
            audio = self.prepare_audio(req)
            return self.render(req, audio.path, lambda f, t: report(0.05 + 0.95 * f, t))
