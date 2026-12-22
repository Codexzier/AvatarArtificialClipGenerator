"""Laufzeit und geschätzte Restzeit während einer Generierung."""
import statistics
import time
from pathlib import Path

from app.history import list_runs


def fmt(seconds: float | None) -> str:
    """Sekunden als m:ss bzw. h:mm:ss; None -> „–“."""
    if seconds is None:
        return "–"
    s = int(round(max(seconds, 0)))
    h, rest = divmod(s, 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}"


class Eta:
    """Restzeit aus dem Tempo des Fortschritts, sobald die Rechenschritte laufen (Ladezeiten verfälschen sonst die
    Schätzung). Davor gilt eine Schätzung aus früheren Läufen (prior), sofern vorhanden."""

    def __init__(self, prior: float | None = None, start_at: float = 0.06, now=time.monotonic):
        self.now, self.prior, self.start_at = now, prior, start_at
        self.t0, self.anchor, self.f = now(), None, 0.0

    def update(self, fraction: float) -> None:
        if fraction is None:
            return
        self.f = max(self.f, min(fraction, 1.0))
        if self.anchor is None and self.f >= self.start_at:
            self.anchor = (self.now(), self.f)

    def elapsed(self) -> float:
        return self.now() - self.t0

    def remaining(self) -> float | None:
        if self.f >= 1.0:
            return 0.0
        if self.anchor:
            t, f = self.anchor
            dt, df = self.now() - t, self.f - f
            if dt > 2 and df > 0.005:
                return (1.0 - self.f) * dt / df
        if self.prior is not None:
            return max(self.prior - self.elapsed(), 0.0)
        return None

    def text(self) -> str:
        rest = self.remaining()
        return f"Laufzeit {fmt(self.elapsed())} · " + (f"Rest ca. {fmt(rest)}" if rest is not None
                                                        else "Restzeit wird geschätzt …")


def history_estimate(outputs_dir: Path, quality: str, width: int, height: int, audio_seconds: float | None = None,
                     kind: str = "avatar") -> float | None:
    """Dauer aus früheren Läufen mit gleicher Qualität und Auflösung. Für Avatar-Clips je Sekunde Audio hochgerechnet,
    für Video→Video (feste Länge) direkt. None ohne passende Läufe."""
    values = []
    for run in list_runs(outputs_dir):
        s = run["settings"]
        if not s.get("duration_s") or s.get("quality") != quality or (s.get("width"), s.get("height")) != (width, height):
            continue
        is_v2v = bool(s.get("frames"))
        if kind == "v2v" and is_v2v:
            values.append(float(s["duration_s"]))
        elif kind == "avatar" and not is_v2v and s.get("audio_seconds") and audio_seconds:
            values.append(float(s["duration_s"]) / float(s["audio_seconds"]) * audio_seconds)
    return statistics.median(values) if values else None
