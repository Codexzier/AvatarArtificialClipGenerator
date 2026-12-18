"""Grafikkarte: Belegung und Prozesse über nvidia-smi (nur Anzeige)."""
import subprocess


def _query(args: list[str]) -> list[list[str]]:
    r = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       timeout=10)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "nvidia-smi fehlgeschlagen")
    return [[c.strip() for c in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]


def gpu_status(query=_query) -> dict | None:
    """{'gpus': [{name, total, used}], 'processes': [{pid, name, used}]} in MiB, oder None ohne nvidia-smi."""
    try:
        gpus = [{"name": n, "total": int(float(t)), "used": int(float(u))}
                for n, t, u in query(["--query-gpu=name,memory.total,memory.used"])]
        procs = []
        for row in query(["--query-compute-apps=pid,process_name,used_memory"]):
            if len(row) >= 3 and row[0].isdigit():
                procs.append({"pid": int(row[0]), "name": row[1], "used": int(float(row[2])) if row[2] else 0})
        return {"gpus": gpus, "processes": procs}
    except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired, ValueError):
        return None


def describe(status: dict | None, own: dict[int, str] | None = None) -> str:
    """Markdown für den Tab „System“. own: PID -> Bezeichnung der eigenen Prozesse."""
    if not status:
        return "Keine NVIDIA-Grafikkarte gefunden (nvidia-smi fehlt oder antwortet nicht)."
    lines = []
    for g in status["gpus"]:
        pct = 100 * g["used"] / g["total"] if g["total"] else 0
        lines.append(f"**{g['name']}:** {g['used'] / 1024:.1f} von {g['total'] / 1024:.1f} GB belegt ({pct:.0f} %)")
    if status["processes"]:
        lines.append("")
        for p in sorted(status["processes"], key=lambda x: -x["used"]):
            label = (own or {}).get(p["pid"])
            name = p["name"].rsplit("/", 1)[-1]
            lines.append(f"- {p['used'] / 1024:.1f} GB · {name} (PID {p['pid']})" + (f" · **{label}**" if label else ""))
    else:
        lines.append("Keine Prozesse belegen die Grafikkarte.")
    return "  \n".join(lines)
