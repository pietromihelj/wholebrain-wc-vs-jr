"""Stato degli esperimenti da terminale (la versione con grafici e' results/monitor.html, da aprire nel browser).

    python monitor.py            una volta
    python monitor.py --segui    si aggiorna ogni 30 secondi (Ctrl+C per uscire)
"""
import argparse
import sys
import time
from pathlib import Path

RADICE = Path(__file__).resolve().parent
sys.path.insert(0, str(RADICE))
from src.utili import monitor  # noqa: E402


def ultima(risultati: Path) -> Path:
    cartelle = [p.parent for p in risultati.glob("**/monitor/index.html")]
    if not cartelle:
        raise SystemExit(f"nessun esperimento in {risultati}")
    recente = lambda p: max(f.stat().st_mtime for f in [p / "index.html", *p.glob("stati/*.json")])
    return max(cartelle, key=lambda p: (any(p.glob("stati/*.json")), recente(p))).parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--risultati", default=str(RADICE / "results"))
    ap.add_argument("--segui", action="store_true")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    while True:
        run = ultima(Path(a.risultati))
        monitor.pagine(run, forza=True)
        print(monitor.testo(run), flush=True)
        if not a.segui:
            return
        time.sleep(30)
        print("\033[2J\033[H", end="")


if __name__ == "__main__":
    main()
