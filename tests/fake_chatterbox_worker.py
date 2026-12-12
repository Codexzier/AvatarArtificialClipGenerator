"""Simuliert den Chatterbox-Hilfsprozess (gleiches Protokoll) für Tests: 10 Zeichen Text = 1 s Ton, 24 kHz."""
import json
import sys
import wave

import numpy as np

FAIL = "--fail-start" in sys.argv
if FAIL:
    print(json.dumps({"ready": False, "error": "CUDA out of memory"}), flush=True)
    sys.exit(1)
print(json.dumps({"ready": True, "device": "cpu"}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if "FEHLER" in req["text"]:
        print(json.dumps({"ok": False, "error": "kaputt"}), flush=True)
        continue
    n = int(24000 * len(req["text"]) / 10)
    with open(req["out"] + ".log", "w") as f:
        json.dump(req, f)
    with wave.open(req["out"], "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes((np.sin(np.arange(n) * 0.05) * 8000).astype("<i2").tobytes())
    print(json.dumps({"ok": True, "out": req["out"], "sr": 24000, "seconds": n / 24000}), flush=True)
