"""Der Zeichenzähler läuft im Browser (JavaScript); er muss dieselben Texte liefern wie die Python-Fassung."""
import os
from pathlib import Path

import pytest

from app.config import load_config
from app.profiles import get_profile
from app.ui import char_info, counter_js, paragraph_info

CHROMIUM = Path("/opt/pw-browsers/chromium")
CASES = [("", "individuell", 1.0), ("Hallo Welt, wie geht es?", "individuell", 1.3), ("x" * 333, "mondschuerfer", 1.0),
         ("", "nachrichtensprecher", 1.0),
         ("Guten Abend.\nHier die Nachrichten.\n\n" + "b" * 140 + "\n\n  \nEnde.", "nachrichtensprecher", 1.0),
         ("a" * 70 + "\n\n" + "b" * 77, "nachrichtensprecher", 1.15),
         ("Hallo [pause 1s] Welt [PAUSE 0,5s] und [pause 500ms] Ende.", "individuell", 1.0, 1.0),
         ("Eins [pause 9s] zwei.\n\nDrei [pause 2 s] vier.", "nachrichtensprecher", 1.0, 1.5)]


@pytest.mark.skipif(not CHROMIUM.exists(), reason="kein Chromium für Playwright vorhanden")
def test_counter_js_matches_python():
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    cfg = load_config()
    js = counter_js(cfg)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=str(CHROMIUM), args=["--no-sandbox"])
        page = browser.new_page()
        for text, prof, speed, *lead in CASES:
            lead = lead[0] if lead else 0.0
            got = page.evaluate(f"([t, p, s, l]) => ({js})(t, p, s, l)", [text, prof, speed, lead])
            p = get_profile(cfg, prof)
            want = (paragraph_info(text, cfg, p, speed, lead) if p and p.get("mode") == "segments"
                    else char_info(text, cfg, lead))
            assert got == want, (text, prof)
        browser.close()
