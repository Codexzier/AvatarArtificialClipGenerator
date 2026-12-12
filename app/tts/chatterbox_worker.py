"""Chatterbox-Hilfsprozess. Läuft in der eigenen Umgebung .venv-chatterbox (eigene torch-/numpy-Versionen).

Protokoll: eine JSON-Zeile pro Anfrage auf stdin, eine JSON-Zeile pro Antwort auf stdout.
  -> {"text": "...", "out": "/pfad.wav", "ref": "/stimme.wav" | null, "language": "de",
      "exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "seed": 0 | null}
  <- {"ok": true, "out": "...", "sr": 24000, "seconds": 2.1}   oder   {"ok": false, "error": "..."}
Beim Start: {"ready": true, "device": "cuda"}. Ende von stdin beendet den Prozess (gibt den VRAM frei).

Modelle laden: python chatterbox_worker.py --download ZIELORDNER [--model v3] [--yes]
"""
import argparse
import json
import os
import sys

REPO_ID = "ResembleAI/chatterbox"
T3_FILES = {"v2": "t3_mtl23ls_v2.safetensors", "v3": "t3_mtl23ls_v3.safetensors"}
OTHER_FILES = ["ve.pt", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"]


def download(target: str, model: str, yes: bool) -> int:
    from huggingface_hub import HfApi, snapshot_download

    wanted = [T3_FILES[model], *OTHER_FILES]
    info = HfApi().model_info(REPO_ID, files_metadata=True)
    total = 0
    for f in info.siblings:
        if f.rfilename in wanted:
            size = (f.size or 0) / 1e9
            have = os.path.exists(os.path.join(target, f.rfilename))
            total += 0 if have else size
            print(f"  {f.rfilename:<45} {size:6.2f} GB{'  [vorhanden]' if have else ''}")
    print(f"Noch zu laden: ca. {total:.2f} GB  (Lizenz: MIT, {REPO_ID})")
    if not yes:
        print("Zum Herunterladen mit --yes erneut starten.")
        return 0
    snapshot_download(repo_id=REPO_ID, local_dir=target, allow_patterns=wanted)
    print("Fertig:", target)
    return 0


def serve(models_dir: str, model: str, device: str) -> int:
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # Ausgaben der Bibliotheken nicht ins Protokoll

    def send(obj):
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    try:
        import torch
        import torchaudio
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tts = ChatterboxMultilingualTTS.from_local(models_dir, device, t3_model=T3_FILES[model])
    except Exception as e:  # noqa: BLE001 - Fehler an die App melden
        send({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    send({"ready": True, "device": device})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req.get("seed") is not None:
                torch.manual_seed(int(req["seed"]))
            wav = tts.generate(req["text"], language_id=req.get("language", "de"),
                               audio_prompt_path=req.get("ref") or None,
                               exaggeration=float(req.get("exaggeration", 0.5)),
                               cfg_weight=float(req.get("cfg_weight", 0.5)),
                               temperature=float(req.get("temperature", 0.8)))
            torchaudio.save(req["out"], wav, tts.sr)
            send({"ok": True, "out": req["out"], "sr": tts.sr, "seconds": wav.shape[-1] / tts.sr})
        except Exception as e:  # noqa: BLE001
            send({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", help="Ordner mit den Chatterbox-Dateien")
    p.add_argument("--model", choices=list(T3_FILES), default="v3")
    p.add_argument("--device", default="auto")
    p.add_argument("--download", metavar="ZIELORDNER")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()
    if a.download:
        return download(a.download, a.model, a.yes)
    return serve(a.models, a.model, a.device)


if __name__ == "__main__":
    sys.exit(main())
