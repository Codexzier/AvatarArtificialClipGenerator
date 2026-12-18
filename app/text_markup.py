"""Sprechpausen im Text: [pause 1s], [pause 0,5s], [pause 500ms] (höchstens MAX_PAUSE Sekunden je Pause)."""
import re

PAUSE_RE = re.compile(r"\[\s*pause\s*(\d+(?:[.,]\d+)?)\s*(ms|s|sek)?\s*\]", re.IGNORECASE)
MAX_PAUSE = 5.0


def _seconds(number: str, unit: str | None) -> float:
    value = float(number.replace(",", "."))
    if (unit or "s").lower() == "ms":
        value /= 1000
    return min(value, MAX_PAUSE)


def split_pauses(text: str) -> list[tuple[str, float]]:
    """Zerlegt den Text in (Textstück, Pause danach in s). Ohne Markierung: [(text, 0.0)]."""
    parts, pos = [], 0
    for m in PAUSE_RE.finditer(text or ""):
        parts.append((text[pos:m.start()].strip(), _seconds(m.group(1), m.group(2))))
        pos = m.end()
    parts.append(((text or "")[pos:].strip(), 0.0))
    return parts


def strip_pauses(text: str) -> tuple[str, float]:
    """Text ohne Markierungen und die Summe der Pausen (für die Längenschätzung)."""
    total = sum(_seconds(m.group(1), m.group(2)) for m in PAUSE_RE.finditer(text or ""))
    return PAUSE_RE.sub("", text or ""), total
