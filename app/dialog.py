"""Profil „Komödie“: Dialogzeilen zweier Sprecher (Tabelle Sprecher | Text)."""
import re

from app.text_markup import strip_pauses

_SPEAKER = re.compile(r"^\s*(?:s(?:precher)?\s*)?([12])\s*$", re.IGNORECASE)
_BULK = re.compile(r"^\s*(?:s(?:precher)?\s*)?([12])\s*[:\-–|)]\s*(.+)$", re.IGNORECASE)


def parse_speaker(value) -> int | None:
    m = _SPEAKER.match(str(value if value is not None else ""))
    return int(m.group(1)) if m else None


def parse_rows(rows) -> list[tuple[int, str]]:
    """Tabellenzeilen [Sprecher, Text] -> [(1|2, Text)]; leere Zeilen entfallen. Unklarer Sprecher -> ValueError."""
    lines = []
    for n, row in enumerate(rows or [], 1):
        if not row or len(row) < 2 or not str(row[1] or "").strip():
            continue
        speaker = parse_speaker(row[0])
        if speaker is None:
            raise ValueError(f"Zeile {n}: Sprecher „{row[0]}“ unklar, bitte 1 oder 2 eintragen.")
        lines.append((speaker, str(row[1]).strip()))
    return lines


def parse_bulk(text: str) -> list[list]:
    """Mehrere Zeilen im Format „1: Text“ bzw. „2: Text“ -> Tabellenzeilen. Zeilen ohne Nummer gehören zum Vorgänger."""
    rows = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        m = _BULK.match(line)
        if m:
            rows.append([m.group(1), m.group(2).strip()])
        elif rows:
            rows[-1][1] += " " + line.strip()
        else:
            rows.append(["1", line.strip()])
    return rows


def dialog_info(lines: list[tuple[int, str]], cfg: dict, prof: dict, speed: float = 1.0, lead_in: float = 0.0) -> str:
    """Geschätzte Länge je Zeile und Restzeit bis zur Grenze (wie beim Nachrichtensprecher)."""
    cps = cfg["limits"]["chars_per_second"] * max(speed or 1.0, 0.1)
    limit = prof.get("max_segment_seconds", cfg["limits"]["max_audio_seconds"])
    if not lines:
        return f"Dialog: je Zeile Sprecher 1 oder 2 und Text · je Zeile max. {limit} s (ca. {int(cps * limit)} Zeichen)"
    rows, total = [], 0.0
    for i, (speaker, text) in enumerate(lines, 1):
        clean, pauses = strip_pauses(text)
        est = len(clean) / cps + pauses + ((lead_in or 0) if i == 1 else 0)
        total += est
        state = "⚠️ zu lang, bitte teilen" if est > limit else f"noch ca. {limit - est:.1f} s frei"
        rows.append(f"Zeile {i} (Sprecher {speaker}): ≈ {est:.1f} s · {state}")
    return "  \n".join(rows) + f"  \n**Gesamt ≈ {total:.0f} s in {len(lines)} Zeilen** (genau: Probehören)"
