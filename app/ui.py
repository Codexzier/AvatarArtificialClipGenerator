"""Gradio-Oberfläche. Engines kommen von außen (Pipeline), die UI kennt keine konkrete Engine."""
import html
import json
import threading
import time
from pathlib import Path

import gradio as gr

from app.audio import EFFECT_LABELS
from app.comfy.client import ComfyCancelled
from app.batch import BatchRunner, parse_bulk, parse_rows
from app.config import resolve_path
from app.eta import Eta, fmt, history_estimate
from app.dialog import dialog_info, parse_bulk as parse_dialog_bulk, parse_rows as parse_dialog
from app.history import list_runs
from app.templates_store import TemplateStore
from app.translate import Translator
from app.tts.chatterbox_engine import add_reference_voice
from app.engines.wan_fun_control import CONTROL_MODES
from app.jobs import JobRequest, Pipeline, SegmentProgress, suggest_resolution
from app.v2v import V2VPipeline, V2VRequest
from app.pipeline import AudioTooLongError
from app import services
from app.settings_store import SettingsStore, pick as pick_setting
from app.system_info import describe, gpu_status
from app.storage import safe_name
from app.text_markup import strip_pauses
from app.profiles import (INDIVIDUAL, clip_id, get_profile, is_dialog, is_export, is_news, is_segments, is_v2v,
                          profile_choices, split_paragraphs)
from app.sysinfo import memory_hint

QUALITY_LABELS = {"preview": "Vorschau (2 s)", "fast": "Schnell", "normal": "Normal", "high": "Hoch"}
HINT_720 = ("**720p:** deutlich längere Laufzeit und mehr Speicherbedarf. Auf 12 GB VRAM besteht die Gefahr "
            "eines Speicherfehlers; im Zweifel 480p wählen.")


def char_info(text: str, cfg: dict, lead_in: float = 0.0) -> str:
    """Zeichenzähler; Pausenmarkierungen zählen als Zeit statt als Zeichen, der Vorlauf zählt mit."""
    cps, limit = cfg["limits"]["chars_per_second"], cfg["limits"]["max_audio_seconds"]
    clean, pauses = strip_pauses(text)
    n, extra = len(clean), pauses + (lead_in or 0)
    info = f"{n} Zeichen ≈ {n / cps + extra:.1f} s"
    if extra:
        info += f" (inkl. {extra:.1f} s Vorlauf/Pausen)"
    return info + f" · Richtwert {int(cps * limit)} Zeichen für {limit} s (genau: Probehören)"


THEME = gr.themes.Soft(spacing_size="sm", radius_size="sm", text_size="sm").set(
    input_padding="3px 8px", block_padding="3px 4px", layout_gap="4px",
    block_label_padding="1px 6px", block_title_padding="0 0 1px 0", button_medium_padding="3px 10px")

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important; font-size: 13px !important;}
.gradio-container .block {padding: 3px 4px !important; min-width: 0 !important;}
.gradio-container .form {gap: 3px !important;}
.gradio-container .row {gap: 6px !important;}
.gradio-container .block-title, .gradio-container label > span {font-size: 11px !important; margin-bottom: 1px !important;}
.gradio-container input, .gradio-container textarea, .gradio-container button {font-size: 12px !important;}
.gradio-container button {min-height: 28px !important; padding: 2px 8px !important;}
.gradio-container .prose p {margin: 0 !important; font-size: 11px !important;}
.gradio-container .tab-wrapper, .gradio-container .tab-container {height: 32px !important;}
.gradio-container .tabitem {padding: 2px 0 !important;}
footer {display: none !important;}
.gradio-container button[role="tab"]:disabled {display: none !important;}
.gradio-container .collapse-mobile {padding-top: 0 !important; padding-bottom: 0 !important;}
"""


def paragraph_info(text: str, cfg: dict, prof: dict, speed: float = 1.0, lead_in: float = 0.0) -> str:
    """Nachrichtensprecher: geschätzte Länge je Absatz und Restzeit bis zur Grenze."""
    cps = cfg["limits"]["chars_per_second"] * max(speed or 1.0, 0.1)
    limit = prof.get("max_segment_seconds", cfg["limits"]["max_audio_seconds"])
    paras = split_paragraphs(text)
    if not paras:
        return f"Absätze durch eine Leerzeile trennen · je Absatz max. {limit} s (ca. {int(cps * limit)} Zeichen)"
    rows, total = [], 0.0
    for i, para in enumerate(paras, 1):
        clean, pauses = strip_pauses(para)
        est = len(clean) / cps + pauses + ((lead_in or 0) if i == 1 else 0)  # Vorlauf nur vor Absatz 1
        total += est
        state = "⚠️ zu lang, bitte teilen" if est > limit else f"noch ca. {limit - est:.1f} s frei"
        rows.append(f"Absatz {i}: ≈ {est:.1f} s · {state}")
    return "  \n".join(rows) + f"  \n**Gesamt ≈ {total:.0f} s in {len(paras)} Teilen** (genau: Probehören)"


def run_in_background(fn):
    """Führt fn(report) in einem Thread aus und liefert laufend (Anteil, Text), damit die Oberfläche Statusmeldungen
    als Text anzeigen kann (z. B. „Lade Chatterbox-Modell …“). Rückgabewert des Generators: Ergebnis von fn."""
    state, result = {"f": 0.0, "t": "Starte …"}, {}

    def report(f, t):
        if f is not None:
            state["f"] = f
        state["t"] = t

    def work():
        try:
            result["ok"] = fn(report)
        except Exception as e:  # im Haupt-Thread ausgewertet
            result["error"] = e

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while worker.is_alive():
        yield state["f"], state["t"]
        worker.join(0.5)
    if "error" in result:
        raise result["error"]
    return result["ok"]


def follow(gen, show):
    """Reicht die Zwischenstände von run_in_background als UI-Ausgaben weiter und gibt das Ergebnis zurück."""
    while True:
        try:
            f, t = next(gen)
        except StopIteration as stop:
            return stop.value
        yield show(f, t)


def segment_html(tracker) -> str:
    """Fortschritt je Absatz als kompakte Liste mit eigenem Balken."""
    colors = {"fertig": "#2e9d5b", "Fehler": "#d64545", "Abgebrochen": "#b07a00"}
    rows = [f'<div style="font-size:12px;margin-bottom:4px"><b>{tracker.overall * 100:.0f} %</b> · '
            f'{html.escape(tracker.message)}</div>']
    for i, it in enumerate(tracker.items, 1):
        state, frac, label = it["state"], it["frac"], it.get("label", f"Absatz {i}")
        text = html.escape(it["text"][:48] + ("…" if len(it["text"]) > 48 else ""))
        detail = html.escape(it["detail"])
        color = colors.get(state, "#6d5dfc")
        rows.append(
            f'<div style="font-size:11px;margin:2px 0"><b>{html.escape(label)}</b> · {html.escape(state)}'
            f'{" · " + detail if detail else ""}<br><span style="opacity:.7">{text}</span>'
            f'<div style="height:5px;border-radius:3px;background:rgba(128,128,128,.25)">'
            f'<div style="height:5px;border-radius:3px;width:{frac * 100:.0f}%;background:{color}"></div></div></div>')
    return "".join(rows)


COLLAPSE_MOBILE_JS = """() => {
  if (window.innerWidth >= 760) return;
  const close = (tries) => {
    const heads = [...document.querySelectorAll('.collapse-mobile button.label-wrap.open')];
    heads.forEach(b => b.click());
    if (!heads.length && tries > 0) setTimeout(() => close(tries - 1), 200);
  };
  setTimeout(() => close(15), 150);
}"""


def counter_js(cfg: dict) -> str:
    """Zeichenzähler/Absatzanzeige als JavaScript (wie char_info/paragraph_info), damit Tippen keine Serveranfragen
    auslöst: jeder Tastendruck lief sonst durch die Warteschlange (bis zu 76 Anfragen gleichzeitig beim Tippen)."""
    conf = {"cps": cfg["limits"]["chars_per_second"], "limit": cfg["limits"]["max_audio_seconds"],
            "profiles": {k: {"mode": p.get("mode"), "max": p.get("max_segment_seconds")}
                         for k, p in cfg.get("profiles", {}).items()}}
    return r"""(t, prof, sp, lead) => {
  const C = %s;
  t = t || ""; sp = sp || 1; lead = lead || 0;
  const RE = /\[\s*pause\s*(\d+(?:[.,]\d+)?)\s*(ms|s|sek)?\s*\]/gi;
  const strip = x => {
    let pauses = 0;
    const clean = x.replace(RE, (m, num, unit) => {
      let v = parseFloat(num.replace(",", ".")); if ((unit || "s").toLowerCase() === "ms") v /= 1000;
      pauses += Math.min(v, 5); return "";
    });
    return [clean, pauses];
  };
  const p = C.profiles[prof];
  if (!p || p.mode !== "segments") {
    const [clean, pauses] = strip(t);
    const n = clean.length, extra = pauses + lead;
    let info = `${n} Zeichen ≈ ${(n / C.cps + extra).toFixed(1)} s`;
    if (extra) info += ` (inkl. ${extra.toFixed(1)} s Vorlauf/Pausen)`;
    return info + ` · Richtwert ${Math.floor(C.cps * C.limit)} Zeichen für ${C.limit} s (genau: Probehören)`;
  }
  const cps = C.cps * Math.max(sp, 0.1), limit = p.max || C.limit;
  const paras = t.trim() ? t.trim().split(/\n\s*\n/).map(b => b.split("\n").map(l => l.trim()).filter(l => l).join(" ")).filter(b => b) : [];
  if (!paras.length) return `Absätze durch eine Leerzeile trennen · je Absatz max. ${limit} s (ca. ${Math.floor(cps * limit)} Zeichen)`;
  let total = 0;
  const rows = paras.map((x, i) => {
    const [clean, pauses] = strip(x);
    const est = clean.length / cps + pauses + (i === 0 ? lead : 0);
    total += est;
    const state = est > limit ? "⚠️ zu lang, bitte teilen" : `noch ca. ${(limit - est).toFixed(1)} s frei`;
    return `Absatz ${i + 1}: ≈ ${est.toFixed(1)} s · ${state}`;
  });
  return rows.join("  \n") + `  \n**Gesamt ≈ ${total.toFixed(0)} s in ${paras.length} Teilen** (genau: Probehören)`;
}""" % json.dumps(conf)


def build_ui(pipeline: Pipeline, v2v: "V2VPipeline | None" = None) -> gr.Blocks:
    cfg = pipeline.cfg
    v = cfg["video"]
    voice_choices = [(f"[{vo.engine}] {vo.label}", vo.id) for vo in pipeline.voices.values()]
    tstore = TemplateStore(cfg["ui"]["motion_templates"],
                           resolve_path(cfg["paths"].get("templates_file", "data/bewegungsvorlagen.json")))
    templates = tstore.all()
    translator = Translator(resolve_path(cfg["translate"]["model_dir"])) if "translate" in cfg else None
    resolutions = list(v["resolutions"])
    ENGINE_CHOICES = [k for k in pipeline.video_engines if k != "infinitetalk"]  # InfiniteTalk nur für die Komödie
    effects = [(label, key) for key, label in EFFECT_LABELS.items()]
    qualities = [(QUALITY_LABELS.get(k, k), k) for k in v["quality"]]
    default_voice = voice_choices[0][1] if voice_choices else None
    cb_engine = pipeline.tts.get("chatterbox")
    cb_installed = bool(cb_engine and getattr(cb_engine, "installed", lambda: False)())
    fps_choices = [(f"{f} fps" + (" (nativ)" if f == v["fps"] else " (interpoliert)"), f) for f in v["output_fps_options"]]
    runner = BatchRunner(pipeline)

    store = SettingsStore(resolve_path(cfg["paths"]["work_dir"]) / "last_settings.json")
    S = store.load()  # zuletzt verwendete Einstellungen
    voice_ids = [vid for _, vid in voice_choices]
    default_voice = pick_setting(S, "voice", default_voice, voice_ids)
    cb_cfg = cfg["tts"].get("chatterbox", {})

    with gr.Blocks(title="Sprechendes Bild") as demo:
        with gr.Row():
            profile = gr.Dropdown(profile_choices(cfg), value=pick_setting(S, "profile", INDIVIDUAL, [k for _, k in profile_choices(cfg)]),
                                  label="Profil", scale=3)
            clip = gr.Textbox(label="Clip-ID (Dateiname)", placeholder="clip_capsules_start", visible=False, scale=3)
        profile_info = gr.Markdown(visible=False)
        hint = memory_hint()
        notes = ([f"⚠️ {hint}"] if hint else []) + (
            ["⚠️ Keine Stimmen gefunden: `python scripts/download_piper_voices.py --yes`"] if not voice_choices else [])
        if notes:
            gr.Markdown("  \n".join(notes))

        with gr.Tabs() as tabs:
            with gr.Tab("Erstellen", id="erstellen") as tab_create:
                # Vorschlag A: links Eingabe, rechts Einstellungen; auf schmalen Bildschirmen (Handy) untereinander
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=340):
                        with gr.Row():
                            image = gr.Image(value=S.get("image") if S.get("image") and Path(S["image"]).is_file() else None,
                                             label="Bild", type="filepath", height=190, sources=["upload", "clipboard"],
                                             scale=2, min_width=120, show_label=False)
                            image2 = gr.Image(value=S.get("image2") if S.get("image2") and Path(S["image2"]).is_file()
                                              else None, label="Sprecher 2", type="filepath", height=190,
                                              sources=["upload", "clipboard"], scale=2, min_width=120, visible=False)
                            text = gr.Textbox(value=pick_setting(S, "text", ""), show_label=False, lines=8, max_lines=12,
                                              placeholder="Text, den die Figur sagt …", scale=3, min_width=180)
                        counter = gr.Markdown(char_info("", cfg))
                        with gr.Column(visible=False) as dialog_box:
                            kp = cfg["profiles"].get("komoedie", {})
                            layout_choices = [(label, key) for key, label in kp.get("layouts", {"cut": "Schnitt"}).items()]
                            with gr.Row():
                                layout = gr.Radio(layout_choices, label="Darstellung", scale=3,
                                                  value=pick_setting(S, "layout", "cut", [k for _, k in layout_choices]))
                                left_speaker = gr.Radio([("links", 1), ("rechts", 2)], label="Sprecher 1 steht",
                                                        value=pick_setting(S, "left_speaker", 1, [1, 2]), scale=2,
                                                        visible=S.get("layout") == "shared")
                            layout_md = gr.Markdown(visible=False)
                            dialog_table = gr.Dataframe(
                                headers=["Sprecher", "Text"], datatype=["str", "str"], type="array",
                                value=S.get("dialog") or [["1", ""]], column_count=(2, "fixed"), row_count=1,
                                interactive=True, wrap=True, max_height=230, column_widths=["16%", "84%"],
                                label="Dialog (Sprecher 1 oder 2)")
                            with gr.Row():
                                add_s1 = gr.Button("＋ Sprecher 1", scale=2)
                                add_s2 = gr.Button("＋ Sprecher 2", scale=2)
                                dialog_clear = gr.Button("Leeren", scale=1)
                            with gr.Accordion("Mehrere Zeilen einfügen (eine Zeile: 1: Text oder 2: Text)", open=False):
                                dialog_bulk = gr.Textbox(show_label=False, lines=3,
                                                         placeholder="1: Wo ist die Kapsel?\n2: Hinter dem Krater, Chefin.")
                                dialog_bulk_add = gr.Button("Einfügen")
                            dialog_md = gr.Markdown()
                        with gr.Accordion("Bewegung", open=True, elem_classes="collapse-mobile"):
                            start_template = pick_setting(S, "template", next(iter(templates)), list(templates))
                            with gr.Row(equal_height=True):
                                template = gr.Dropdown(list(templates), value=start_template,
                                                       label="Bewegungs-Vorlage", scale=5)
                                tpl_add = gr.Button("＋", scale=0, min_width=42)
                                tpl_del = gr.Button("🗑", scale=0, min_width=42, visible=tstore.is_user(start_template))
                            with gr.Group(visible=False) as tpl_box:
                                tpl_title = gr.Textbox(label="Titel der neuen Vorlage", placeholder="Kommandantin ernst")
                                tpl_de = gr.Textbox(label="Beschreibung (Deutsch)", lines=2,
                                                    placeholder="Die Kommandantin blickt ernst in die Kamera …")
                                tpl_translate = gr.Button("Übersetzen")
                                tpl_en = gr.Textbox(label="Prompt (Englisch, wird verwendet; anpassbar)", lines=2)
                                with gr.Row():
                                    tpl_save = gr.Button("Vorlage speichern", variant="primary")
                                    tpl_cancel = gr.Button("Abbrechen")
                                tpl_msg = gr.Markdown()
                            prompt = gr.Textbox(label="Bewegungs-Prompt", lines=2, max_lines=3,
                                                value=pick_setting(S, "prompt", next(iter(templates.values()))))
                    with gr.Column(scale=6, min_width=340):
                        with gr.Row():
                            voice = gr.Dropdown(voice_choices, value=default_voice, label="Stimme", scale=3)
                            voice2 = gr.Dropdown(voice_choices, value=pick_setting(S, "voice2", default_voice, voice_ids),
                                                 label="Stimme Sprecher 2", scale=3, visible=False)
                            effect = gr.Dropdown(effects, value=pick_setting(S, "effect", cfg["tts"]["effect"],
                                                                             [k for _, k in effects]),
                                                 label="Effekt", scale=2)
                        with gr.Accordion("Feineinstellungen", open=True, elem_classes="collapse-mobile"):
                            with gr.Row():
                                speed = gr.Slider(0.6, 1.6, value=pick_setting(S, "speed", cfg["tts"]["speed"], lo=0.6, hi=1.6),
                                                  step=0.05, label="Tempo")
                                pause = gr.Slider(0.0, 1.5, value=pick_setting(S, "pause", cfg["tts"]["sentence_pause"], lo=0,
                                                                               hi=1.5), step=0.05, label="Satzpause (s)")
                                lead_in = gr.Slider(0.0, 3.0, value=pick_setting(S, "lead_in", cfg["tts"].get("lead_in", 1.0),
                                                                                 lo=0, hi=3),
                                                    step=0.1, label="Vorlauf (s)")
                            cb = cfg["tts"].get("chatterbox", {})
                            is_cb = (default_voice or "").startswith("chatterbox/")
                            with gr.Row(visible=is_cb) as cb_row:
                                expressiveness = gr.Slider(0.25, 2.0, value=pick_setting(S, "expressiveness",
                                                                                         cb.get("expressiveness", 0.5),
                                                                                         lo=0.25, hi=2.0), step=0.05,
                                                           label="Ausdruck (Chatterbox)")
                                cfg_weight = gr.Slider(0.0, 1.0, value=pick_setting(S, "cfg_weight", cb.get("cfg_weight", 0.5),
                                                                                    lo=0, hi=1),
                                                       step=0.05, label="Stimmführung (Chatterbox)")
                            with gr.Row():
                                seed = gr.Number(value=int(pick_setting(S, "seed", 0, lo=0)), precision=0, label="Seed",
                                                 scale=2, min_width=90)
                                random_seed = gr.Checkbox(value=bool(pick_setting(S, "random_seed", True, [True, False])),
                                                          label="Zufälliger Seed", scale=2, min_width=110)
                                transition = gr.Dropdown([("Harter Schnitt", "cut"), ("Überblendung", "crossfade")],
                                                         value=pick_setting(S, "transition", "cut", ["cut", "crossfade"]),
                                                         label="Übergang zwischen Absätzen", visible=False, scale=3)
                        with gr.Row():
                            resolution = gr.Dropdown(resolutions, value=pick_setting(S, "resolution", "480p quer", resolutions),
                                                     label="Auflösung", scale=1)
                            quality = gr.Dropdown(qualities, value=pick_setting(S, "quality", "fast",
                                                                                [k for _, k in qualities]),
                                                  label="Qualität", scale=1)
                            fps = gr.Dropdown(fps_choices, value=pick_setting(S, "fps", v["fps"], [f for _, f in fps_choices]),
                                              label="Bildrate", scale=1)
                        with gr.Row():
                            export_dir = gr.Textbox(label="Zielordner der .mpg-Datei (Profil)", visible=False, scale=3)
                            overwrite = gr.Checkbox(value=False, label="Vorhandene Clips überschreiben", visible=False,
                                                    scale=2)
                        res_hint = gr.Markdown()
                with gr.Row():
                    listen = gr.Button("🔊 Probehören", scale=2)
                    go = gr.Button("🎬 Erzeugen", variant="primary", scale=3)
                    stop = gr.Button("⏹", variant="stop", scale=1, min_width=40)
                status = gr.Markdown()
                seg_panel = gr.HTML(visible=False)
                listen_audio = gr.Audio(show_label=False, interactive=False, autoplay=True, visible=False)
                with gr.Accordion("Weitere Optionen: Pausen, eigene Stimme, Engine", open=False):
                    gr.Markdown("Pause im Text: `[pause 1s]`, `[pause 0,5s]` oder `[pause 500ms]` (max. 5 s). "
                                "Vorlauf: Stille, bevor die Figur zu sprechen beginnt.")
                    with gr.Accordion("Neue Stimme aus Referenz-Audio (Chatterbox, 5–15 s)", open=False,
                                      visible=cb_installed):
                        with gr.Row():
                            ref_audio = gr.Audio(label="Referenz", type="filepath", sources=["upload", "microphone"],
                                                 scale=3)
                            with gr.Column(scale=2):
                                ref_name = gr.Textbox(label="Name der Stimme", placeholder="kommandantin")
                                ref_save = gr.Button("Stimme speichern")
                    engine = gr.Dropdown(ENGINE_CHOICES, value=ENGINE_CHOICES[0],
                                         label="Video-Engine")

            # nur im Profil „Entwurfs Video zu Video“ aktiv (deaktivierte Tabs blendet das CSS aus)
            with gr.Tab("Video→Video", id="v2v", visible=v2v is not None, interactive=False) as tab_v2v:
                vc = cfg.get("v2v", {})
                with gr.Row():
                    v_in = gr.Video(label=f"Eingabe-Clip (max. {vc.get('max_seconds', 5)} s)", sources=["upload"],
                                    height=110, scale=1)
                    v_ref = gr.Image(label="Referenzbild (optional)", type="filepath", height=110,
                                     sources=["upload", "clipboard"], scale=1)
                v_prompt = gr.Textbox(value=pick_setting(S, "v_prompt", ""), show_label=False, lines=2, max_lines=3,
                                      placeholder="Was soll zu sehen sein? z. B. Ein Mondfahrzeug fährt über Regolith …")
                with gr.Row():
                    v_style = gr.Dropdown([(s["label"], k) for k, s in vc.get("styles", {}).items()],
                                          value=pick_setting(S, "v_style", "fotorealistisch", list(vc.get("styles", {}))),
                                          label="Stil", scale=1)
                    v_control = gr.Dropdown([(label, k) for k, label in CONTROL_MODES.items()],
                                            value=pick_setting(S, "v_control", "canny", list(CONTROL_MODES)),
                                            label="Steuerung", scale=1)
                with gr.Row():
                    v_res = gr.Dropdown(list(vc.get("resolutions", {})),
                                        value=pick_setting(S, "v_res", next(iter(vc.get("resolutions", {"": 0}))),
                                                           list(vc.get("resolutions", {}))),
                                        label="Auflösung (24 fps)", scale=1)
                    v_quality = gr.Dropdown([(QUALITY_LABELS.get(k, k), k) for k in vc.get("quality", {})],
                                            value=pick_setting(S, "v_quality", "normal", list(vc.get("quality", {}))),
                                            label="Qualität", scale=1)
                with gr.Row():
                    v_go = gr.Button("🎬 Clip erzeugen", variant="primary", scale=3)
                    v_stop = gr.Button("⏹", variant="stop", scale=1, min_width=40)
                v_status = gr.Markdown()
                with gr.Accordion("Mehr: Dateiname, Seed, Ton", open=False):
                    with gr.Row():
                        v_name = gr.Textbox(value=pick_setting(S, "v_name", "v2v"), label="Dateiname")
                        v_seed = gr.Number(value=0, precision=0, label="Seed")
                        v_random = gr.Checkbox(value=True, label="Zufälliger Seed")
                    v_audio = gr.Checkbox(value=bool(pick_setting(S, "v_audio", True, [True, False])),
                                          label="Ton des Eingabe-Clips übernehmen")

            with gr.Tab("Liste", id="liste") as tab_list:
                jobs = gr.Dataframe(headers=["Dateiname", "Text", "Status"], datatype=["str", "str", "str"],
                                    value=[["", "", ""]], type="array", column_count=(3, "fixed"), row_count=1,
                                    interactive=True, static_columns=[2], wrap=True, max_height=130,
                                    column_widths=["22%", "50%", "28%"])
                with gr.Row():
                    add_cur = gr.Button("＋ Text aus „Erstellen“", scale=2)
                    clear = gr.Button("Leeren", scale=1)
                with gr.Accordion("Mehrere Einträge einfügen (eine Zeile: name | text)", open=False):
                    bulk = gr.Textbox(show_label=False, lines=3, placeholder="begruessung | Hallo und willkommen.")
                    bulk_add = gr.Button("Einfügen")
                with gr.Row():
                    start_list = gr.Button("▶ Liste starten", variant="primary", scale=3)
                    stop_list = gr.Button("⏹", variant="stop", scale=1, min_width=40)
                list_status = gr.Markdown("Einstellungen von „Erstellen“ gelten für alle Einträge. "
                                          "Erst wird die Sprache aller Texte vorbereitet, dann Video für Video erzeugt.")

            with gr.Tab("Ergebnis", id="ergebnis"):
                video = gr.Video(label="Ergebnis", interactive=False, height=280)
                result_info = gr.Markdown()

            with gr.Tab("Verlauf", id="verlauf") as history_tab:
                refresh = gr.Button("Aktualisieren")
                table = gr.Dataframe(headers=["Zeit", "Dauer", "Stufe", "Auflösung", "Seed", "Text"], interactive=False,
                                     max_height=120)
                h_video = gr.Video(label="Clip", interactive=False, height=200)
                with gr.Accordion("settings.json", open=False):
                    h_json = gr.Code(language="json", show_label=False)

            with gr.Tab("System", id="system") as system_tab:
                gpu_info = gr.Markdown("Grafikkarte wird abgefragt …")
                with gr.Row():
                    sys_refresh = gr.Button("Aktualisieren", scale=1)
                    sys_free = gr.Button("VRAM freigeben", variant="primary", scale=1)
                    sys_restart = gr.Button("ComfyUI neu starten", variant="stop", scale=1)
                sys_status = gr.Markdown("„VRAM freigeben“ entlädt die Modelle dieser App (ComfyUI, Chatterbox). "
                                         "„ComfyUI neu starten“ bricht einen laufenden Job ab (nur im Dienstbetrieb).")

        # --- Ereignisse ------------------------------------------------------------------------
        def text_info(t, prof_key, sp, lead=0.0):
            prof = get_profile(cfg, prof_key)
            return paragraph_info(t, cfg, prof, sp, lead) if is_segments(prof) else char_info(t, cfg, lead)

        # Leichte Ereignisse: Zähler läuft im Browser, der Rest ohne Warteschlange und nur mit dem letzten Stand
        light = dict(queue=False, trigger_mode="always_last", show_progress="hidden")
        for source in (text, speed, lead_in):
            source.change(None, [text, profile, speed, lead_in], counter, js=counter_js(cfg), **light)
        # --- Bewegungs-Vorlagen: Auswahl, neu anlegen (mit Übersetzung), löschen -----------------------
        def on_template(title):
            all_t = tstore.all()
            return (gr.update(value=all_t[title]) if title in all_t else gr.update(),
                    gr.update(visible=tstore.is_user(title)))

        template.change(on_template, template, [prompt, tpl_del], **light)
        tpl_add.click(lambda: (gr.update(visible=True), "", "", "", ""), None,
                      [tpl_box, tpl_title, tpl_de, tpl_en, tpl_msg], **light)
        tpl_cancel.click(lambda: gr.update(visible=False), None, tpl_box, **light)

        def do_translate(text_de):
            if not (text_de or "").strip():
                raise gr.Error("Bitte zuerst eine deutsche Beschreibung eingeben.")
            if translator is None or not translator.available():
                return gr.update(), ("Übersetzer nicht installiert (`python scripts/download_translator.py --yes`, "
                                     "ca. 150 MB). Den englischen Prompt kannst du auch selbst eintragen.")
            return translator.translate(text_de), "Übersetzt. Prüfen, bei Bedarf anpassen, dann speichern."

        tpl_translate.click(do_translate, tpl_de, [tpl_en, tpl_msg], show_progress="minimal")

        def do_save_template(title, text_de, text_en):
            try:
                tstore.save(title, text_de, text_en)
            except ValueError as e:
                raise gr.Error(str(e))
            title = title.strip()
            return (gr.update(choices=tstore.titles(), value=title), text_en.strip(), gr.update(visible=False),
                    gr.update(visible=True), f"Vorlage **{title}** gespeichert.")

        tpl_save.click(do_save_template, [tpl_title, tpl_de, tpl_en], [template, prompt, tpl_box, tpl_del, status],
                       **light)

        def do_delete_template(title):
            if not tstore.delete(title):
                return gr.update(), gr.update(), gr.update(), "Eingebaute Vorlagen lassen sich nicht löschen."
            first = tstore.titles()[0]
            return (gr.update(choices=tstore.titles(), value=first), tstore.all()[first], gr.update(visible=False),
                    f"Vorlage **{title}** gelöscht.")

        tpl_del.click(do_delete_template, template, [template, prompt, tpl_del, status], **light)
        resolution.change(lambda r: HINT_720 if r.startswith("720") else "", resolution, res_hint, **light)
        image.change(lambda p, prof: gr.update(value=suggest_resolution(Path(p), v["resolutions"]))
                     if p and prof == INDIVIDUAL else gr.update(), [image, profile], resolution, **light)

        def dialog_text(rows, sp, lead):
            try:
                lines = parse_dialog(rows)
            except ValueError as e:
                return f"⚠️ {e}"
            return dialog_info(lines, cfg, get_profile(cfg, "komoedie") or {}, sp, lead)

        def on_profile(key, t, sp, lead=0.0, rows=None, lay="cut"):
            prof = get_profile(cfg, key)
            news, dialog, draft = is_news(prof), is_dialog(prof), is_v2v(prof)
            multi = news or dialog
            hide = gr.update(visible=False)
            # Gradio 6 blendet Tabs per Update nicht aus; deaktivierte Tabs versteckt stattdessen das CSS
            common = (gr.update(interactive=draft and v2v is not None), gr.update(interactive=not multi and not draft),
                      gr.update(visible=multi), gr.update(lines=8, max_lines=14 if news else 12, visible=not dialog,
                      placeholder="Absätze durch eine Leerzeile trennen …" if news else "Text, den die Figur sagt …"),
                      gr.update(value=text_info(t, key, sp, lead), visible=not dialog), gr.update(visible=multi, value=""),
                      gr.update(interactive=not draft), gr.Tabs(selected="v2v" if draft else "erstellen"),
                      gr.update(visible=dialog and lay != "shared"), gr.update(visible=dialog),
                      gr.update(value=dialog_text(rows, sp, lead) if dialog else "", visible=dialog),
                      gr.update(visible=dialog), gr.update(label="Stimme Sprecher 1" if dialog else "Stimme"),
                      gr.update(show_label=dialog, label=image_label(lay) if dialog else "Bild"))
            if draft:
                info = (f"**{prof['label']}:** ein vorhandener Clip (max. {cfg.get('v2v', {}).get('max_seconds', 5)} s) "
                        "gibt die Bewegung vor, Prompt und Stil das Aussehen (24 fps)"
                        + ("" if v2v is not None else " · ⚠️ nicht verfügbar"))
                return (gr.update(interactive=True), gr.update(interactive=True), hide,
                        gr.update(value=info, visible=True), hide, hide, *common)
            if multi:
                info = (f"**{prof['label']}:** je Zeile ein Video mit Bild und Stimme des Sprechers (max. "
                        f"{prof['max_segment_seconds']} s je Zeile), am Ende zusammengeschnitten" if dialog else
                        f"**{prof['label']}:** je Absatz ein Video (max. {prof['max_segment_seconds']} s), "
                        "am Ende zusammengeschnitten")
                return (gr.update(interactive=True), gr.update(interactive=True),
                        gr.update(visible=True, label="Dateiname", value="komoedie" if dialog else "nachrichten"),
                        gr.update(value=info, visible=True), hide, hide, *common)
            if not is_export(prof):
                return (gr.update(interactive=True), gr.update(interactive=True), hide, hide, hide, hide, *common)
            info = (f"**{prof['label']}:** {prof['size'][0]}×{prof['size'][1]} · {prof['fps']} fps · MPEG-1/MP2 "
                    f"{prof['audio_rate'] // 1000} kHz mono · `.mpg` · max. {prof['max_seconds']} s")
            return (gr.update(value=prof["resolution"], interactive=False), gr.update(value=prof["fps"], interactive=False),
                    gr.update(visible=True, label="Clip-ID (Dateiname)", value=""), gr.update(value=info, visible=True),
                    gr.update(value=prof["export_dir"], visible=True), gr.update(visible=True), *common)

        profile_outputs = [resolution, fps, clip, profile_info, export_dir, overwrite, tab_v2v, tab_list, transition, text,
                           counter, seg_panel, tab_create, tabs, image2, dialog_box, dialog_md, voice2, voice, image]
        profile.change(on_profile, [profile, text, speed, lead_in, dialog_table, layout], profile_outputs, **light)

        def image_label(lay):
            return "Bild mit beiden Figuren" if lay == "shared" else "Sprecher 1"

        def on_layout(lay):
            shared = lay == "shared"
            hint = ("Beide Figuren in **einem** Bild (InfiniteTalk, 25 fps, höchstens 480p). Die Figur von Sprecher 1 "
                    "steht auf der gewählten Seite, die andere auf der anderen. Bildrate nativ 25 fps (die Wahl „16 fps“ "
                    "ergibt hier 25 fps). Benötigt die Modelle "
                    "`scripts/download_models.py --set dialog`." if shared else "")
            return (gr.update(visible=not shared), gr.update(visible=shared), gr.update(value=hint, visible=shared),
                    gr.update(label=image_label(lay), show_label=True))

        layout.change(on_layout, layout, [image2, left_speaker, layout_md, image], **light)

        # --- Komödie: Dialogtabelle ---------------------------------------------------------------
        def parse_dialog_or_error(rows):
            try:
                lines = parse_dialog(rows)
            except ValueError as e:
                raise gr.Error(str(e))
            if not lines:
                raise gr.Error("Bitte mindestens eine Dialogzeile eingeben (Sprecher 1 oder 2 und Text).")
            return lines

        def rows_of(rows):
            """Dialogzeilen ohne leere Zeilen (eine leere Startzeile wird so beim Hinzufügen ersetzt)."""
            return [list(r[:2]) for r in (rows or []) if len(r) >= 2 and str(r[1] or "").strip()]

        add_s1.click(lambda rows: rows_of(rows) + [["1", ""]], dialog_table, dialog_table, **light)
        add_s2.click(lambda rows: rows_of(rows) + [["2", ""]], dialog_table, dialog_table, **light)
        dialog_clear.click(lambda: [["1", ""]], None, dialog_table, **light)
        dialog_bulk_add.click(lambda rows, b: (rows_of(rows) + parse_dialog_bulk(b), ""), [dialog_table, dialog_bulk],
                              [dialog_table, dialog_bulk], **light)
        for source in (dialog_table, speed, lead_in):
            source.change(lambda rows, prof_key, sp, lead: dialog_text(rows, sp, lead)
                          if is_dialog(get_profile(cfg, prof_key)) else gr.update(),
                          [dialog_table, profile, speed, lead_in], dialog_md, **light)

        # --- Zuletzt verwendete Einstellungen ------------------------------------------------------
        remembered = {"profile": profile, "clip": clip, "image": image, "text": text, "voice": voice, "effect": effect,
                      "speed": speed, "pause": pause, "expressiveness": expressiveness, "cfg_weight": cfg_weight,
                      "resolution": resolution, "quality": quality, "fps": fps, "seed": seed,
                      "random_seed": random_seed, "transition": transition, "export_dir": export_dir,
                      "template": template, "prompt": prompt, "lead_in": lead_in,
                      "v_prompt": v_prompt, "v_style": v_style, "v_control": v_control, "v_res": v_res,
                      "v_quality": v_quality, "v_name": v_name, "v_audio": v_audio,
                      "image2": image2, "voice2": voice2, "dialog": dialog_table, "layout": layout,
                      "left_speaker": left_speaker}

        def remember(*values):
            data = dict(zip(remembered, values))
            data["image"] = store.keep_image(data["image"])
            data["image2"] = store.keep_image(data["image2"], "last_image2")
            data["dialog"] = rows_of(data["dialog"]) or None
            store.save(data)

        def on_restore(key, t, sp, lead=0.0, rows=None, lay="cut"):
            """Beim Start: Profil samt Folgen (Tabs, Sperren) anwenden, dann gespeicherte Clip-ID/Zielordner einsetzen."""
            out = list(on_profile(key, t, sp, lead, rows, lay))
            prof = get_profile(cfg, key)
            if prof and S.get("clip"):
                out[2] = {**out[2], "value": S["clip"]}
            if is_export(prof) and S.get("export_dir"):
                out[4] = {**out[4], "value": S["export_dir"]}
            if is_export(prof):  # das Profil legt Auflösung und Bildrate fest
                out[0], out[1] = {**out[0]}, {**out[1]}
            return tuple(out)

        # Auf schmalen Bildschirmen (Handy) die Klappbereiche zuklappen, damit die Seite kompakt bleibt wie bisher
        demo.load(None, None, None, js=COLLAPSE_MOBILE_JS)
        demo.load(on_restore, [profile, text, speed, lead_in, dialog_table, layout], profile_outputs, **light)
        demo.load(lambda lay: on_layout(lay)[1:3], layout, [left_speaker, layout_md], **light)

        voice.change(lambda vid: gr.update(visible=(vid or "").startswith("chatterbox/")), voice, cb_row, **light)

        def do_save_voice(path, name):
            if not path:
                raise gr.Error("Bitte zuerst eine Referenzaufnahme hochladen oder aufnehmen.")
            if not (name or "").strip():
                raise gr.Error("Bitte einen Namen für die Stimme eingeben.")
            target = add_reference_voice(Path(path), name, resolve_path(cfg["paths"]["voices_dir"]))
            pipeline.refresh_voices()
            choices = [(f"[{vo.engine}] {vo.label}", vo.id) for vo in pipeline.voices.values()]
            return gr.update(choices=choices, value=f"chatterbox/{target.stem}"), f"Stimme **{target.stem}** gespeichert."

        ref_save.click(do_save_voice, [ref_audio, ref_name], [voice, status])

        def do_listen(t, vid, sp, pa, ef, ex, cw, prof_key, ql, lead, vid2, rows):
            prof = get_profile(cfg, prof_key)
            news = is_segments(prof)
            dialog = parse_dialog_or_error(rows) if is_dialog(prof) else None
            if not dialog and not (t or "").strip():
                raise gr.Error("Bitte zuerst einen Text eingeben.")

            def task(report):
                say = lambda message: report(None, message)  # noqa: E731
                if news:
                    req = JobRequest(Path("."), t, vid, sp, pa, ef, "", "", "fast", profile=prof_key,
                                     expressiveness=ex, cfg_weight=cw, lead_in=lead, voice2_id=vid2, dialog=dialog)
                    return pipeline.preview_segments(req, say)
                return pipeline.preview_audio(t, vid, sp, pa, ef, expressiveness=ex, cfg_weight=cw, status=say,
                                              lead_in=lead)

            try:
                result = yield from follow(run_in_background(task), lambda f, msg: (gr.update(), f"⏳ {msg}"))
            except (AudioTooLongError, ValueError, RuntimeError) as e:
                raise gr.Error(str(e))
            if news:
                wav, lengths = result
                detail = " · ".join(f"{i}: {s:.1f} s" for i, s in enumerate(lengths, 1))
                yield (gr.update(value=str(wav), visible=True),
                       f"Probe: **{sum(lengths):.1f} s** in {len(lengths)} {'Zeilen' if dialog else 'Absätzen'} ({detail})")
                return
            yield (gr.update(value=str(result.path), visible=True),
                   f"Probe: **{result.duration:.1f} s** (maximal {cfg['limits']['max_audio_seconds']} s)")

        listen.click(remember, list(remembered.values()), None, **light)
        listen.click(do_listen, [text, voice, speed, pause, effect, expressiveness, cfg_weight, profile, quality, lead_in,
                                 voice2, dialog_table],
                     [listen_audio, status])

        def prior_estimate(t, res, ql, sp, lead, prof) -> float | None:
            """Dauer aus früheren Läufen, hochgerechnet auf die geschätzte Audiolänge des Textes."""
            if is_export(prof):
                res = prof["resolution"]
            w, h = v["resolutions"].get(res, (0, 0))
            clean, pauses = strip_pauses(t)
            audio = len(clean) / (cfg["limits"]["chars_per_second"] * max(sp or 1, 0.1)) + pauses + (lead or 0)
            return history_estimate(pipeline.outputs, ql, w, h, audio)

        def do_generate(img, t, vid, sp, pa, ef, pr, res, ql, sd, rnd, eng, fps_, prof_key, cid, exp, over, ex, cw,
                        trans, lead, img2, vid2, rows, lay, left):
            prof = get_profile(cfg, prof_key)
            export, news, is_dlg = is_export(prof), is_segments(prof), is_dialog(prof)
            dialog = parse_dialog_or_error(rows) if is_dlg else None
            if not img:
                raise gr.Error("Bitte ein Bild hochladen" + (" (Sprecher 1)." if is_dlg else "."))
            shared = is_dlg and lay == "shared"
            if is_dlg and not shared and not img2:
                raise gr.Error("Bitte ein Bild für Sprecher 2 hochladen.")
            if shared and max(v["resolutions"][res]) > 832:
                raise gr.Error("Im gemeinsamen Bild geht höchstens 480p. Bitte „480p quer“ oder „quadratisch“ wählen.")
            if not dialog and not (t or "").strip():
                raise gr.Error("Bitte einen Text eingeben.")
            if export and not clip_id(cid, ""):
                raise gr.Error("Bitte eine Clip-ID eingeben (z. B. clip_capsules_start).")
            name = (clip_id(cid) if export else safe_name(cid, "komoedie" if is_dlg else "nachrichten") if news
                    else "video")
            req = JobRequest(Path(img), t, vid, sp, pa, ef, pr, res, ql, None if rnd else int(sd), eng, int(fps_),
                             name=name, profile=prof_key, export_dir=(exp or None) if export else None,
                             overwrite=bool(over), expressiveness=ex, cfg_weight=cw, transition=trans if news else None,
                             lead_in=lead, image2=Path(img2) if is_dlg and img2 and not shared else None,
                             voice2_id=vid2 if is_dlg else None, dialog=dialog, layout="shared" if shared else "cut",
                             left_speaker=int(left or 1))
            tracker, result = SegmentProgress(), {}
            eta = Eta(prior_estimate(t, res, ql, sp, lead, prof), start_at=0.09 if news else 0.06)

            def show(f, msg):
                eta.update(f)
                return f"{f * 100:.0f} % · {msg} · {eta.text()}"

            def work():
                try:
                    result["ok"] = pipeline.run_segments(req, None, tracker)
                except Exception as e:  # im Haupt-Thread ausgewertet
                    result["error"] = e

            try:
                if news:  # eigener Thread, damit die Absatz-Balken laufend aktualisiert werden
                    worker = threading.Thread(target=work, daemon=True)
                    worker.start()
                    while worker.is_alive():
                        yield (gr.update(), gr.update(), show(tracker.overall, tracker.message),
                               gr.update(), segment_html(tracker))
                        worker.join(0.7)
                    if "error" in result:
                        raise result["error"]
                    run_dir, info = result["ok"]
                else:
                    run_dir, info = yield from follow(
                        run_in_background(lambda report: pipeline.run(req, report)),
                        lambda f, msg: (gr.update(), gr.update(), show(f, msg), gr.update(), ""))
            except ComfyCancelled:
                yield None, "Abgebrochen.", "Abgebrochen.", gr.Tabs(), segment_html(tracker) if news else ""
                return
            except (AudioTooLongError, ValueError, RuntimeError, FileExistsError) as e:
                raise gr.Error(str(e))
            msg = (f"Fertig: `{run_dir.name}` · Seed {info['seed']} · "
                   f"{info['audio_seconds']} s · {info['width']}x{info['height']} · {info['fps']} fps"
                   + (f" · {info['segments']} Teile" if info.get("segments") else "")
                   + (f" · exportiert: `{info['export']}`" if info.get("export") else "")
                   + f" · Dauer {fmt(info.get('duration_s'))}")
            yield (str(run_dir / info["filename"]), msg, msg, gr.Tabs(selected="ergebnis"),
                   segment_html(tracker) if news else "")

        go.click(remember, list(remembered.values()), None, **light)
        go.click(do_generate, [image, text, voice, speed, pause, effect, prompt, resolution, quality, seed,
                               random_seed, engine, fps, profile, clip, export_dir, overwrite, expressiveness,
                               cfg_weight, transition, lead_in, image2, voice2, dialog_table, layout, left_speaker],
                 [video, result_info, status, tabs, seg_panel], concurrency_limit=1, concurrency_id="gpu",
                 show_progress_on=[status])
        stop.click(runner.cancel, None, None, queue=False)
        stop_list.click(runner.cancel, None, None, queue=False)

        # --- Video -> Video ------------------------------------------------------------------
        def do_v2v(vid_in, ref, pr, st, ctl, res, ql, nm, sd, rnd, aud):
            if not vid_in:
                raise gr.Error("Bitte einen Eingabe-Clip hochladen.")
            req = V2VRequest(Path(vid_in), pr or "", st, ctl, res, ql, None if rnd else int(sd),
                             Path(ref) if ref else None, bool(aud), nm or "v2v")
            w, h = cfg["v2v"]["resolutions"].get(res, (0, 0))
            eta = Eta(history_estimate(pipeline.outputs, ql, w, h, kind="v2v"), start_at=0.04)

            def show(f, msg):
                eta.update(f)
                return gr.update(), gr.update(), f"{f * 100:.0f} % · {msg} · {eta.text()}", gr.update()

            try:
                run_dir, info = yield from follow(run_in_background(lambda report: v2v.run(req, report)), show)
            except ComfyCancelled:
                yield None, "Abgebrochen.", "Abgebrochen.", gr.Tabs()
                return
            except (ValueError, RuntimeError) as e:
                raise gr.Error(str(e))
            msg = (f"Fertig: `{run_dir.name}` · Seed {info['seed']} · {info['seconds']} s · "
                   f"{info['width']}x{info['height']} · 24 fps · Dauer {fmt(info.get('duration_s'))}")
            yield str(run_dir / info["filename"]), msg, msg, gr.Tabs(selected="ergebnis")

        if v2v is not None:
            v_go.click(remember, list(remembered.values()), None, **light)
            v_go.click(do_v2v, [v_in, v_ref, v_prompt, v_style, v_control, v_res, v_quality, v_name, v_seed, v_random,
                                v_audio], [video, result_info, v_status, tabs], concurrency_limit=1,
                       concurrency_id="gpu", show_progress_on=[v_status])
            v_stop.click(v2v.cancel, None, None, queue=False)
            v_res.change(lambda r: "**720p:** langsam (grob 10–30 min) und speicherintensiv." if "1280" in r else "",
                         v_res, v_status)

        # --- Job-Liste -----------------------------------------------------------------------
        def non_empty(rows):
            return [r for r in (rows or []) if any(str(c or "").strip() for c in r[:2])]

        add_cur.click(lambda rows, t: non_empty(rows) + [["", t or "", ""]], [jobs, text], jobs)
        clear.click(lambda: [["", "", ""]], None, jobs)
        bulk_add.click(lambda rows, b: (non_empty(rows) + [r + [""] for r in parse_bulk(b)], ""), [jobs, bulk],
                       [jobs, bulk])

        def do_batch(rows, img, vid, sp, pa, ef, pr, res, ql, sd, rnd, eng, fps_, prof_key, exp, over, ex, cw, lead):
            if not img:
                raise gr.Error("Bitte ein Bild hochladen (Tab „Erstellen“).")
            prof = get_profile(cfg, prof_key)
            items = parse_rows(rows, clip_id if prof else safe_name)
            if not items:
                raise gr.Error("Die Liste enthält keinen Text.")
            template = JobRequest(Path(img), "", vid, sp, pa, ef, pr, res, ql, int(sd), eng, int(fps_), profile=prof_key,
                                  export_dir=(exp or None) if prof else None, overwrite=bool(over),
                                  expressiveness=ex, cfg_weight=cw, lead_in=lead)
            try:
                runner.start(items, template, bool(rnd))
            except RuntimeError as e:
                raise gr.Error(str(e))
            eta = Eta(start_at=0.11)
            while runner.running:
                eta.update(runner.progress)
                yield [it.row() for it in items], f"{runner.progress * 100:.0f} % · {runner.message} · {eta.text()}"
                time.sleep(1)
            ok = sum(it.status == "fertig" for it in items)
            yield [it.row() for it in items], (f"{runner.message}: {ok} von {len(items)} fertig (Ordner `outputs/`) · "
                                               f"Dauer {fmt(eta.elapsed())}")

        start_list.click(remember, list(remembered.values()), None, **light)
        start_list.click(do_batch, [jobs, image, voice, speed, pause, effect, prompt, resolution, quality, seed,
                                    random_seed, engine, fps, profile, export_dir, overwrite, expressiveness,
                                    cfg_weight, lead_in], [jobs, list_status], concurrency_limit=1,
                         concurrency_id="gpu")

        def load_history():
            runs = list_runs(pipeline.outputs)
            rows = [[r["name"], fmt(r["settings"].get("duration_s")), r["settings"].get("quality", ""),
                     f"{r['settings'].get('width', '')}x{r['settings'].get('height', '')}", r["settings"].get("seed", ""),
                     (r["settings"].get("text", "") or "")[:80]] for r in runs]
            return rows

        def pick(evt: gr.SelectData):
            runs = list_runs(pipeline.outputs)
            r = runs[evt.index[0]]
            return str(r["video"]), json.dumps(r["settings"], indent=2, ensure_ascii=False, default=str)

        refresh.click(load_history, None, table)
        history_tab.select(load_history, None, table)

        # --- System: Grafikkarte, VRAM freigeben, ComfyUI neu starten ------------------------------
        comfy = next((e.client for e in pipeline.video_engines.values() if hasattr(e, "client")), None)

        def own_processes() -> dict[int, str]:
            own = {}
            for name, engine in pipeline.tts.items():
                proc = getattr(engine, "_proc", None)
                if proc and proc.poll() is None:
                    own[proc.pid] = f"diese App ({name})"
            try:
                main_pid = services.systemctl("show", "-p", "MainPID", "--value", services.COMFY).stdout.strip()
                if main_pid.isdigit() and int(main_pid):
                    own[int(main_pid)] = "ComfyUI dieser App"
            except (FileNotFoundError, OSError):
                pass
            return own

        def gpu_text():
            return describe(gpu_status(), own_processes())

        def do_free():
            pipeline.release_tts()
            if comfy:
                comfy.free()
            time.sleep(1.5)  # ComfyUI gibt den Speicher kurz verzögert frei
            return gpu_text(), "Modelle entladen und VRAM freigegeben (ComfyUI und Chatterbox)."

        def do_restart_comfy():
            if not services.is_active(services.COMFY):
                return gpu_text(), ("ComfyUI läuft nicht als Dienst. Neustart nur im Dienstbetrieb "
                                    "(scripts/install_services.sh), sonst die App neu starten.")
            ok = services.restart(services.COMFY)
            return gpu_text(), ("ComfyUI wird neu gestartet (ca. 30 s)." if ok else "Neustart fehlgeschlagen, siehe Cockpit.")

        for trigger in (system_tab.select, sys_refresh.click):
            trigger(gpu_text, None, gpu_info, queue=False, show_progress="hidden")
        sys_free.click(do_free, None, [gpu_info, sys_status], queue=False)
        sys_restart.click(do_restart_comfy, None, [gpu_info, sys_status], queue=False)
        table.select(pick, None, [h_video, h_json])
    return demo
