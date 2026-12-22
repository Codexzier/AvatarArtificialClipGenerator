"""Pipeline für die Oberfläche: Text -> Audio -> Video -> Muxen -> Speichern."""
import dataclasses
import random
import time
import uuid
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

from app.audio import _ffmpeg, trim_audio, wav_duration
from app.config import resolve_path
from app.engines.base import VideoEngine, VideoSettings
from app.eta import fmt
from app.pipeline import AudioResult, AudioTooLongError, make_audio
from app.storage import safe_name, save_run
from app.tts.base import TTSEngine, TTSSettings, Voice
from app.profiles import clip_id, export_path, get_profile, is_export, is_segments, split_paragraphs
from app.video_post import concat_clips, export_mpeg, mux_audio, pad_audio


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
    transition: str | None = None   # Nachrichtensprecher: cut | crossfade (None = aus dem Profil)
    profile: str = "individuell"
    export_dir: str | None = None   # Profil: Zielordner der .mpg-Datei
    overwrite: bool = False         # Profil: vorhandene Datei im Zielordner überschreiben
    expressiveness: float = 0.5     # Chatterbox: Ausdruck
    cfg_weight: float = 0.5         # Chatterbox: Stimmführung
    lead_in: float = 0.0            # Sekunden Stille vor dem Sprechen (Oberfläche: aus config tts.lead_in)


def timing(started: float) -> dict:
    """Start und Dauer eines Jobs für settings.json (Verlauf)."""
    return {"started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
            "duration_s": round(time.time() - started, 1)}


@dataclass
class SegmentProgress:
    """Fortschritt je Absatz (Nachrichtensprecher) für die Anzeige; wird vom Arbeits-Thread aktualisiert."""
    items: list = field(default_factory=list)
    overall: float = 0.0
    message: str = ""

    def start(self, paragraphs: list[str]) -> None:
        self.items = [{"text": t, "state": "wartet", "frac": 0.0, "detail": ""} for t in paragraphs]

    def update(self, number: int, **values) -> None:
        if 0 < number <= len(self.items):
            self.items[number - 1].update(values)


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
                      cfg_weight: float = 0.5, status=None, lead_in: float = 0.0) -> AudioResult:
        v = self._voice(voice_id)
        limit = self.cfg["limits"]["max_audio_seconds"]
        prof = get_profile(self.cfg, profile)
        if prof:
            limit = min(limit, prof.get("max_seconds") or prof.get("max_segment_seconds") or limit)
        engine = self.tts[v.engine]
        engine.status = status  # z. B. "Lade Chatterbox-Modell …" in der Oberfläche anzeigen
        try:
            return make_audio(text, engine, v, TTSSettings(speed, pause, expressiveness, cfg_weight), effect,
                              self.work, limit, lead_in)
        finally:
            engine.status = None

    def check_target(self, req: JobRequest) -> Path | None:
        """Profil: Zieldatei bestimmen; vorhandene Dateien werden nicht stillschweigend überschrieben."""
        prof = get_profile(self.cfg, req.profile)
        if not is_export(prof):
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

    def prepare_audio(self, req: JobRequest, status=None) -> AudioResult:
        """Sprache erzeugen (CPU); in der Vorschau-Stufe auf die Testlänge gekürzt."""
        audio = self.preview_audio(req.text, req.voice_id, req.speed, req.pause, req.effect, req.profile,
                                   req.expressiveness, req.cfg_weight, status, req.lead_in)
        limit = self.cfg["video"]["quality"][req.quality].get("max_seconds")
        if limit and audio.duration > limit:
            return AudioResult(trim_audio(audio.path, audio.path.with_name(audio.path.stem + "_trim.wav"), limit), limit)
        return audio

    def _make_video(self, req: JobRequest, wav: Path, report, keep_models: bool) -> tuple[Path, Path, dict]:
        """Video zu fertigem Audio erzeugen und Ton muxen. Gibt (Video mit Ton, stummes Video, Einstellungen) zurück."""
        self.release_tts()  # VRAM für das Videomodell freimachen
        v = self.cfg["video"]
        q = v["quality"][req.quality]
        prof = get_profile(self.cfg, req.profile)
        if is_export(prof):  # das Exportprofil bestimmt Auflösung und Bildrate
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
        info = {**asdict(req), "image": req.image.name, "motion_prompt": req.prompt, "seed": seed,
                "steps": q["steps"], "cfg": q["cfg"], "lora": q["lora"], "width": w, "height": h,
                "fps": req.fps, "audio_seconds": round(wav_duration(wav), 2), "voice": req.voice_id,
                "filename": f"{safe_name(req.name)}.mp4", "models": self.cfg["engines"].get(req.engine, {})}
        return final, silent, info

    def render(self, req: JobRequest, wav: Path, progress=None, keep_models: bool = False,
               started: float | None = None) -> tuple[Path, dict]:
        """Video zu fertigem Audio erzeugen, Ton muxen, speichern. Gibt (Ergebnisordner, settings) zurück.
        started: Startzeit des ganzen Jobs (time.time()) für die Dauer im Verlauf; sonst ab hier gemessen."""
        report = progress or (lambda f, t: None)
        started = started or time.time()
        final, silent, info = self._make_video(req, wav, report, keep_models)
        prof = get_profile(self.cfg, req.profile)
        if is_export(prof):
            target = self.check_target(dataclasses.replace(req, overwrite=True))
            info["export"] = str(export_mpeg(silent, wav, target, prof))
        info.update(timing(started))
        run_dir = save_run(self.outputs, final, wav, req.image, info, req.name)
        report(1.0, "Fertig")
        return run_dir, info

    # --- Nachrichtensprecher: Absatz für Absatz ---------------------------------------------------
    def _segment_audio(self, req: JobRequest, report, tracker: "SegmentProgress | None" = None
                       ) -> list[tuple[str, Path, float]]:
        """Sprache aller Absätze (erst alle, dann die Videos). Mit Absatzpause am Ende jedes Absatzes außer dem letzten."""
        prof = get_profile(self.cfg, req.profile)
        paras = split_paragraphs(req.text)
        if not paras:
            raise ValueError("Bitte einen Text eingeben (Absätze durch eine Leerzeile trennen).")
        if len(paras) > prof.get("max_segments", 30):
            raise ValueError(f"Zu viele Absätze ({len(paras)}), erlaubt sind {prof.get('max_segments', 30)}.")
        limit = prof.get("max_segment_seconds", self.cfg["limits"]["max_audio_seconds"])
        tracker = tracker or SegmentProgress()
        tracker.start(paras)
        out = []
        for i, text in enumerate(paras, 1):
            frac = 0.08 * (i - 1) / len(paras)
            report(frac, f"Sprache: Absatz {i}/{len(paras)}")
            tracker.update(i, state="Sprache", detail="wird erzeugt")

            def status(message, i=i, frac=frac):
                tracker.update(i, detail=message)
                report(frac, f"Absatz {i}: {message}")

            try:
                # Vorlauf nur vor dem ersten Absatz; zwischen den Absätzen sorgt die Absatzpause für Luft
                audio = self.prepare_audio(dataclasses.replace(req, text=text, lead_in=req.lead_in if i == 1 else 0.0),
                                           status)
            except AudioTooLongError as e:
                tracker.update(i, state="Fehler", detail="zu lang")
                raise AudioTooLongError(f"Absatz {i}: {e} Bitte den Absatz teilen (Leerzeile einfügen).") from e
            except Exception as e:
                tracker.update(i, state="Fehler", detail=str(e)[:80])
                raise
            wav, seconds = audio.path, audio.duration
            pause = min(prof.get("paragraph_pause", 0.0), limit - seconds) if i < len(paras) else 0.0
            if pause > 0.01:
                wav = pad_audio(wav, wav.with_name(wav.stem + "_p.wav"), pause)
                seconds += pause
            tracker.update(i, state="Sprache fertig", detail=f"{seconds:.1f} s")
            out.append((text, wav, seconds))
        return out

    def preview_segments(self, req: JobRequest, status=None) -> tuple[Path, list[float]]:
        """Probehören im Nachrichtensprecher-Profil: alle Absätze als eine Datei und die gemessenen Längen."""
        parts = self._segment_audio(req, lambda f, t: status(t) if status else None)
        out = self.work / f"news_preview_{uuid.uuid4().hex[:8]}.wav"
        list_file = out.with_suffix(".txt")
        list_file.write_text("".join(f"file '{p}'\n" for _, p, _ in parts), encoding="utf-8")
        _ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-ac", "1", "-c:a", "pcm_s16le", str(out)])
        return out, [s for _, _, s in parts]

    def run_segments(self, req: JobRequest, progress=None, tracker: "SegmentProgress | None" = None
                     ) -> tuple[Path, dict]:
        """Längerer Text: je Absatz ein Video (gleicher Seed, Modelle bleiben geladen), dann zusammenschneiden.
        `tracker` erhält den Fortschritt je Absatz (für die Anzeige in der Oberfläche)."""
        tracker = tracker or SegmentProgress()
        started = time.time()

        def report(f, t):
            tracker.overall, tracker.message = f, t
            if progress:
                progress(f, t)

        prof = get_profile(self.cfg, req.profile)
        transition = req.transition or prof.get("transition", "cut")
        crossfade = prof.get("crossfade_seconds", 0.3) if transition == "crossfade" else 0.0
        req = dataclasses.replace(req, seed=req.seed if req.seed is not None else random.randint(0, 2**32 - 1))
        engine = self.video_engines[req.engine]
        with self._lock:
            parts = self._segment_audio(req, report, tracker)
            n, clips, infos = len(parts), [], []
            try:
                for i, (text, wav, seconds) in enumerate(parts, 1):
                    def seg_report(f, t, i=i):
                        tracker.update(i, state="Video", frac=f, detail=t)
                        report(0.08 + 0.87 * ((i - 1) + f) / n, f"Absatz {i}/{n}: {t}")

                    tracker.update(i, state="Video", frac=0.0, detail="startet")
                    seg_start = time.time()
                    try:
                        final, _, info = self._make_video(dataclasses.replace(req, text=text), wav, seg_report,
                                                          keep_models=i < n)
                    except Exception as e:
                        tracker.update(i, state="Abgebrochen" if "abgebrochen" in str(e).lower() else "Fehler",
                                       detail=str(e)[:80])
                        raise
                    tracker.update(i, state="fertig", frac=1.0,
                                   detail=f"{seconds:.1f} s Audio · {fmt(time.time() - seg_start)} Rechenzeit")
                    clips.append(final)
                    infos.append({"text": text, "seconds": round(seconds, 2)})
            finally:
                engine.keep_models = False
                engine.release()
            report(0.96, f"Schneide {n} Teile zusammen")
            joined = concat_clips(clips, self.work / f"news_{uuid.uuid4().hex[:8]}.mp4", crossfade)
            full_wav = joined.with_suffix(".wav")
            _ffmpeg(["-i", str(joined), "-vn", "-ac", "1", "-c:a", "pcm_s16le", str(full_wav)])
            info.update(timing(started))
            info.update(text=req.text, paragraphs=infos, segments=n, transition=transition,
                        audio_seconds=round(wav_duration(full_wav), 2), filename=f"{safe_name(req.name)}.mp4")
            extra = {f"teil_{i:02d}.mp4": c for i, c in enumerate(clips, 1)}
            run_dir = save_run(self.outputs, joined, full_wav, req.image, info, req.name, extra)
            report(1.0, "Fertig")
            return run_dir, info

    def run(self, req: JobRequest, progress=None) -> tuple[Path, dict]:
        """Einzeljob: Audio + Video. Fehler als Exceptions mit verständlicher Meldung."""
        report = progress or (lambda f, t: None)
        started = time.time()
        with self._lock:
            self.check_target(req)  # vor der Berechnung: Clip-ID und Zieldatei prüfen
            report(0.0, "Erzeuge Audio")
            audio = self.prepare_audio(req, lambda m: report(0.02, m))
            return self.render(req, audio.path, lambda f, t: report(0.05 + 0.95 * f, t), started=started)
