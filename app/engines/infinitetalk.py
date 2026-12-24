"""InfiniteTalk (Wan 2.1 I2V 14B + InfiniteTalk-Erweiterung) über ComfyUI: zwei Figuren in einem Bild.

Grundlage ist die offizielle ComfyUI-Vorlage „video_wan2_1_infinitetalk“ (Node WanInfiniteTalkToVideo, Modus
„two_speakers“, je Figur eine Maske). Das Video entsteht in Abschnitten von höchstens 81 Bildern (25 fps); jeder
weitere Abschnitt setzt mit den letzten 9 Bildern des vorigen fort.

Die Abschnitte werden an den Sprecherwechseln geschnitten, sodass in jedem Abschnitt genau eine Figur spricht:
Ihre Tonspur geht an Tonspur 1 und ihre Maske an Maske 1; die andere Figur erhält nur einen kurzen Schnipsel Stille,
der hinter dem Abschnitt liegt, und bleibt dadurch stumm (so verfährt der Node selbst bei zwei Tonspuren: die zweite
beginnt erst nach dem Ende der ersten).
"""
import math
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from app.audio import convert_for_engine, read_wav, silence, write_wav
from app.comfy.client import ComfyCancelled, ComfyClient, ComfyOutOfMemory
from app.engines.base import ProgressFn, VideoEngine, VideoSettings
from app.engines.frames import cleanup_comfy_output, download_frames
from app.video_post import frames_to_video

FPS = 25
RATE = 16000                 # wav2vec2 erwartet 16 kHz mono
MOTION = 9                   # Bilder Bewegungskontext aus dem vorigen Abschnitt (Vorgabe des Nodes)
FIRST_MAX = 81               # erster Abschnitt: 81 Bilder (4·k + 1)
NEXT_MAX = 72                # weitere Abschnitte: 81 − 9 neue Bilder (Vielfaches von 4)
NODE = "WanInfiniteTalkToVideo"

NEGATIVE_DEFAULT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


@dataclass
class Chunk:
    part: int        # Index des Dialogteils (Zeile), zu dem der Abschnitt gehört
    speaker: int     # 1 oder 2: wer in diesem Abschnitt spricht
    start: int       # erstes neues Bild (Index im ganzen Video)
    new: int         # Anzahl neuer Bilder

    @property
    def first(self) -> bool:
        return self.start == 0

    @property
    def length(self) -> int:
        """Bilder, die der Node erzeugt (beim Fortsetzen inklusive der 9 Kontextbilder)."""
        return self.new if self.first else MOTION + self.new

    @property
    def ctx_start(self) -> int:
        """Erstes Bild des Tonfensters (beim Fortsetzen 9 Bilder vor dem ersten neuen)."""
        return self.start if self.first else self.start - MOTION


def plan_chunks(parts: list[tuple[int, float]], fps: int = FPS) -> list[Chunk]:
    """Teilt den Dialog in Abschnitte. parts = [(Sprecher, Dauer in s), ...] in zeitlicher Reihenfolge.

    Jeder Abschnitt gehört zu genau einer Zeile. Abschnittsgrenzen fallen auf das letzte gültige Bild vor dem Ende
    der Zeile (höchstens 3 Bilder = 0,12 s früher, also in die Pause nach der Zeile); der Rest wandert in die
    nächste Zeile. Der letzte Abschnitt wird aufgerundet, das Video später auf die Tonlänge gekürzt."""
    total = math.ceil(sum(d for _, d in parts) * fps - 1e-6)
    chunks, pos, t = [], 0, 0.0
    for i, (speaker, dur) in enumerate(parts):
        t += dur
        last = i == len(parts) - 1
        end = total if last else round(t * fps)
        while pos < end:
            remaining = end - pos
            if pos == 0:
                pieces = math.ceil(remaining / FIRST_MAX)
                n = min(FIRST_MAX, math.ceil(remaining / pieces))
                n = (n - 1) // 4 * 4 + 1 if not (last and pieces == 1) else min(FIRST_MAX, (n + 2) // 4 * 4 + 1)
                if not last or pieces > 1:
                    n = max(n, MOTION)  # der nächste Abschnitt braucht 9 Bilder Kontext
            else:
                pieces = math.ceil(remaining / NEXT_MAX)
                n = min(NEXT_MAX, math.ceil(remaining / pieces))
                n = n // 4 * 4 if not (last and pieces == 1) else min(NEXT_MAX, math.ceil(n / 4) * 4)
            if n <= 0 or (n < 4 and pos > 0):
                break  # Rest (unter 4 Bildern) übernimmt die nächste Zeile
            chunks.append(Chunk(i, speaker, pos, n))
            pos += n
    return chunks


def speaker_tracks(parts: list[tuple[int, np.ndarray]]) -> dict[int, np.ndarray]:
    """Je Sprecher eine Tonspur über den ganzen Dialog: eigene Zeilen, sonst Stille."""
    total = sum(len(a) for _, a in parts)
    tracks = {1: np.zeros(total, dtype=np.int16), 2: np.zeros(total, dtype=np.int16)}
    pos = 0
    for speaker, audio in parts:
        tracks[speaker][pos:pos + len(audio)] = audio
        pos += len(audio)
    return tracks


def window(track: np.ndarray, start_frame: int, frames: int, fps: int = FPS, rate: int = RATE) -> np.ndarray:
    """Ausschnitt der Tonspur für die Bilder [start, start + frames); hinter dem Ende mit Stille aufgefüllt."""
    a, n = start_frame * rate // fps, frames * rate // fps
    out = np.zeros(n, dtype=np.int16)
    piece = track[a:a + n]
    out[:len(piece)] = piece
    return out


def make_masks(width: int, height: int, split: float = 0.5) -> tuple[Image.Image, Image.Image]:
    """Masken für die linke und die rechte Bildhälfte (weiß = Figur), in Zielgröße des Videos."""
    x = max(1, min(width - 1, round(width * split)))
    left = Image.new("L", (width, height), 0)
    left.paste(255, (0, 0, x, height))
    right = Image.new("L", (width, height), 0)
    right.paste(255, (x, 0, width, height))
    return left.convert("RGB"), right.convert("RGB")


def build_workflow(models: dict, s: VideoSettings, image: str, masks: dict[int, str], audios: list[str],
                   quiet: str, chunks: list[Chunk], prefix: str) -> tuple[dict, list[str]]:
    """API-Workflow für alle Abschnitte. masks = {Sprecher: hochgeladene Maske}, audios = Ton je Abschnitt.
    Rückgabe: (Workflow, IDs der Sampler in Reihenfolge)."""
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": models["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": models["lora"], "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["clip"], "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        "5": {"class_type": "ModelPatchLoader", "inputs": {"name": models["patch"]}},
        "6": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": models["audio_encoder"]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": s.prompt, "clip": ["3", 0]}},
        "9": {"class_type": "LoadImage", "inputs": {"image": image}},
        "10": {"class_type": "LoadImageMask", "inputs": {"image": masks[1], "channel": "red"}},
        "11": {"class_type": "LoadImageMask", "inputs": {"image": masks[2], "channel": "red"}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "LoadAudio", "inputs": {"audio": quiet}},
        "14": {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["6", 0], "audio": ["13", 0]}},
    }
    if s.negative_prompt:
        g["8"] = {"class_type": "CLIPTextEncode", "inputs": {"text": s.negative_prompt, "clip": ["3", 0]}}
    else:  # wie die Vorlage: bei cfg 1 wirkt der Negativ-Prompt nicht, daher genügt eine Null-Bedingung
        g["8"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}}
    if not s.use_lora:
        del g["2"]
    model = ["2", 0] if s.use_lora else ["1", 0]
    mask_node = {1: ["10", 0], 2: ["11", 0]}
    samplers, previous = [], None
    for k, c in enumerate(chunks):
        b = 1000 + 10 * k   # gleich lange IDs: die Ausgabe wird nach Node-ID sortiert
        other = 2 if c.speaker == 1 else 1
        ids = {n: str(b + i) for i, n in enumerate("audio enc talk noise sched guide sample decode keep save".split())}
        g[ids["audio"]] = {"class_type": "LoadAudio", "inputs": {"audio": audios[k]}}
        g[ids["enc"]] = {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["6", 0],
                                                                        "audio": [ids["audio"], 0]}}
        talk = {"mode": "two_speakers", "mode.audio_encoder_output_2": ["14", 0],
                "mode.mask_1": mask_node[c.speaker], "mode.mask_2": mask_node[other],
                "model": model, "model_patch": ["5", 0], "positive": ["7", 0], "negative": ["8", 0],
                "vae": ["4", 0], "width": s.width, "height": s.height, "length": c.length,
                "start_image": ["9", 0], "audio_encoder_output_1": [ids["enc"], 0],
                "motion_frame_count": MOTION, "audio_scale": 1.0}
        if previous:
            talk["previous_frames"] = previous
        g[ids["talk"]] = {"class_type": NODE, "inputs": talk}
        g[ids["noise"]] = {"class_type": "RandomNoise", "inputs": {"noise_seed": s.seed}}
        g[ids["sched"]] = {"class_type": "BasicScheduler", "inputs": {"model": [ids["talk"], 0], "scheduler": "normal",
                                                                      "steps": s.steps, "denoise": 1.0}}
        g[ids["guide"]] = {"class_type": "CFGGuider", "inputs": {"model": [ids["talk"], 0], "positive": [ids["talk"], 1],
                                                                 "negative": [ids["talk"], 2], "cfg": s.cfg}}
        g[ids["sample"]] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": [ids["noise"], 0], "guider": [ids["guide"], 0], "sampler": ["12", 0],
            "sigmas": [ids["sched"], 0], "latent_image": [ids["talk"], 3]}}
        g[ids["decode"]] = {"class_type": "VAEDecode", "inputs": {"samples": [ids["sample"], 0], "vae": ["4", 0]}}
        # neue Bilder (ohne die Kontextbilder vorne) speichern
        g[ids["keep"]] = {"class_type": "ImageFromBatch", "inputs": {"image": [ids["decode"], 0],
                                                                     "batch_index": c.length - c.new, "length": c.new}}
        g[ids["save"]] = {"class_type": "SaveImage", "inputs": {"images": [ids["keep"], 0],
                                                                "filename_prefix": f"{prefix}_{k:03d}"}}
        # die letzten 9 Bilder sind der Kontext für den nächsten Abschnitt
        ctx = str(b + 900_000)
        g[ctx] = {"class_type": "ImageFromBatch", "inputs": {"image": [ids["decode"], 0],
                                                             "batch_index": c.length - MOTION, "length": MOTION}}
        previous = [ctx, 0]
        samplers.append(ids["sample"])
    return g, samplers


class InfiniteTalkEngine(VideoEngine):
    name = "infinitetalk"
    fps = FPS

    def __init__(self, models: dict, client: ComfyClient, comfyui_dir: Path | None = None):
        self.models, self.client, self.comfyui_dir = models, client, comfyui_dir

    def cancel(self) -> None:
        self.client.interrupt()

    def release(self) -> None:
        self.client.free()

    def steps_for(self, quality: str) -> int:
        return int(self.models.get("steps", {}).get(quality, 6))

    def generate(self, image: Path, wav: Path, settings: VideoSettings, work_dir: Path,
                 progress: ProgressFn | None = None) -> Path:
        """Eine Figur spricht (Sprecher 1 links)."""
        return self.generate_dialog(image, [(1, wav)], settings, work_dir, progress)

    def generate_dialog(self, image: Path, parts: list[tuple[int, Path]], settings: VideoSettings, work_dir: Path,
                        progress: ProgressFn | None = None, part_progress=None, left_speaker: int = 1,
                        split: float = 0.5) -> Path:
        """parts = [(Sprecher, WAV der Zeile inkl. Pause), ...]. Liefert ein stummes Video in Länge aller Zeilen.
        part_progress(index, anteil) meldet den Fortschritt je Zeile."""
        if not self.client.is_up():
            raise RuntimeError("ComfyUI läuft nicht. Bitte zuerst scripts/start_comfyui.sh starten.")
        if not self.client.has_node(NODE):
            raise RuntimeError("Dieses ComfyUI kennt InfiniteTalk noch nicht. Bitte ComfyUI aktualisieren "
                               "(im ComfyUI-Ordner: git pull, danach ComfyUI neu starten).")
        work_dir.mkdir(parents=True, exist_ok=True)
        job = uuid.uuid4().hex[:8]
        audio = []
        for i, (speaker, wav) in enumerate(parts):
            samples, _ = read_wav(convert_for_engine(wav, work_dir / f"{job}_p{i}_16k.wav", RATE, 1))
            audio.append((speaker, samples))
        duration = sum(len(a) for _, a in audio) / RATE
        chunks = plan_chunks([(sp, len(a) / RATE) for sp, a in audio])
        tracks = speaker_tracks(audio)

        image_name = self.client.upload(image, f"{job}_{image.name}")
        left, right = make_masks(settings.width, settings.height, split)
        side = {left_speaker: left, 3 - left_speaker: right}
        masks = {}
        for sp in (1, 2):
            path = work_dir / f"{job}_maske{sp}.png"
            side[sp].save(path)
            masks[sp] = self.client.upload(path, path.name)
        quiet = work_dir / f"{job}_stille.wav"
        write_wav(quiet, silence(RATE, 0.2), RATE)
        quiet_name = self.client.upload(quiet, quiet.name)
        audio_names = []
        for k, c in enumerate(chunks):
            path = work_dir / f"{job}_a{k:03d}.wav"
            write_wav(path, window(tracks[c.speaker], c.ctx_start, c.length), RATE)
            audio_names.append(self.client.upload(path, path.name))

        prefix = f"avatargen/{job}/frame"
        graph, samplers = build_workflow(self.models, settings, image_name, masks, audio_names, quiet_name,
                                         chunks, prefix)
        total = sum(c.new for c in chunks)
        before = [sum(c.new for c in chunks[:k]) for k in range(len(chunks))]

        def on_progress(node: str, value: int, maximum: int):
            if node not in samplers:
                return
            k = samplers.index(node)
            c, f = chunks[k], value / max(maximum, 1)
            if progress:
                progress(min((before[k] + f * c.new) / total, 1.0) * 0.95,
                         f"Abschnitt {k + 1}/{len(chunks)} (Sprecher {c.speaker}), Schritt {value}/{maximum}")
            if part_progress:
                mine = [j for j, x in enumerate(chunks) if x.part == c.part]
                part_progress(c.part, (mine.index(k) + f) / len(mine))

        try:
            if progress:
                progress(0.0, f"Starte ({len(chunks)} Abschnitte, {settings.steps} Schritte)")
            history = self.client.run(graph, on_progress)
            frames_dir = work_dir / f"{job}_frames"
            download_frames(self.client, history, frames_dir)
            if progress:
                progress(0.97, "Berechne Zwischenbilder" if settings.output_fps != FPS else "Setze Video zusammen")
            out = frames_to_video(frames_dir, FPS, duration, work_dir / f"{job}_silent.mp4", settings.output_fps)
            shutil.rmtree(frames_dir, ignore_errors=True)
            cleanup_comfy_output(self.comfyui_dir, prefix)
            if progress:
                progress(1.0, "Fertig")
            return out
        except ComfyOutOfMemory as e:
            raise RuntimeError("Der Grafikspeicher (VRAM) reicht nicht aus. Bitte „480p quer“ oder „quadratisch“ "
                               f"wählen und andere GPU-Programme schließen. ({e})") from e
        except ComfyCancelled:
            raise
        finally:
            if not self.keep_models:
                self.client.free()
