"""Startet die Oberfläche. Mit --server im Heimnetz erreichbar (Login Pflicht)."""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # alles bleibt lokal

from app.comfy.client import ComfyClient
from app.config import load_config, resolve_path
from app.engines.infinitetalk import InfiniteTalkEngine
from app.engines.wan_fun_control import WanFunControlEngine
from app.engines.wan_s2v import WanS2VEngine
from app.jobs import Pipeline
from app.v2v import V2VPipeline
from app.tts.registry import available_engines, discover_voices
from app.ui import CSS, THEME, build_ui


def build_pipeline(cfg: dict) -> Pipeline:
    tts = available_engines(cfg)
    voices = discover_voices(tts, resolve_path(cfg["paths"]["voices_dir"]))
    cc, v = cfg["comfyui"], cfg["video"]
    wan = WanS2VEngine(cfg["engines"]["wan_s2v"], ComfyClient(cc["host"], cc["port"]),
                       resolve_path(cfg["paths"]["comfyui_dir"]), v["fps"], v["tail_tolerance_frames"], v["trim_frames"])
    engines = {wan.name: wan}
    if "infinitetalk" in cfg["engines"]:  # Komödie „Gemeinsames Bild“; nicht in der Engine-Auswahl der Oberfläche
        it = InfiniteTalkEngine(cfg["engines"]["infinitetalk"], ComfyClient(cc["host"], cc["port"]),
                                resolve_path(cfg["paths"]["comfyui_dir"]))
        engines[it.name] = it
    return Pipeline(cfg, tts, voices, engines)


def build_v2v(cfg: dict, pipeline: Pipeline) -> V2VPipeline | None:
    if "v2v" not in cfg or "engines_v2v" not in cfg:
        return None
    cc = cfg["comfyui"]
    engine = WanFunControlEngine(cfg["engines_v2v"]["wan_fun_control_5b"], ComfyClient(cc["host"], cc["port"]),
                                 resolve_path(cfg["paths"]["comfyui_dir"]))
    v2v = V2VPipeline(cfg, engine, pipeline._lock)  # gemeinsame Sperre: immer nur ein GPU-Job
    v2v.release_tts = pipeline.release_tts
    return v2v


def main(argv: list[str] | None = None):
    import argparse

    from app import auth

    a = argparse.ArgumentParser(description="Sprechendes Bild")
    a.add_argument("--server", action="store_true", help="im Heimnetz erreichbar, mit Login (Fernbetrieb)")
    args = a.parse_args(argv)
    cfg = load_config()
    host, login = cfg["ui"]["host"], None
    if args.server:
        login = auth.verifier()
        if login is None:
            raise SystemExit("Für den Servermodus fehlt ein Passwort: scripts/set_password.sh")
        host = cfg.get("server", {}).get("host", "0.0.0.0")
    pipeline = build_pipeline(cfg)
    demo = build_ui(pipeline, build_v2v(cfg, pipeline))
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=host, server_port=cfg["ui"]["port"], css=CSS, theme=THEME, auth=login,
                auth_message="Sprechendes Bild: bitte anmelden",
                allowed_paths=[str(resolve_path(cfg["paths"]["outputs_dir"])), str(resolve_path(cfg["paths"]["work_dir"]))])


if __name__ == "__main__":
    main()
