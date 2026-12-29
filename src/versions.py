"""Niente va perso quando uno script viene rilanciato: prima di scrivere, i salvataggi gia' presenti vengono messi in

    results/versioni/<data_ora>_<script>/<stesso percorso che avevano>

Il risultato nuovo sta sempre al solito posto (cosi' gli altri script lo trovano), quelli vecchi restano nelle versioni.
Ogni script chiama `keep(...)` sui percorsi che sta per scrivere. Con VERSIONI_OFF=1 non fa nulla (lo usa chi lancia
altri script e ha gia' salvato tutto).
"""
from __future__ import annotations

import datetime
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "results" / "versioni"
_folder: Path | None = None


def _new_folder() -> Path:
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_{Path(sys.argv[0]).stem or 'python'}"
    path, i = STORE / stamp, 1
    while path.exists():
        i += 1
        path = STORE / f"{stamp}_{i}"
    path.mkdir(parents=True)
    return path


def keep(*targets, move: bool = False) -> None:
    """Salva nelle versioni i file/cartelle che esistono gia'. `move=True` li sposta (lo script riparte da zero),
    altrimenti li copia (lo script aggiunge o sovrascrive sopra, l'originale resta nella versione)."""
    global _folder
    if os.environ.get("VERSIONI_OFF"):
        return
    for target in targets:
        src = Path(target).resolve()
        if not src.exists() or (src.is_dir() and not any(src.iterdir())):
            continue
        if _folder is None:
            _folder = _new_folder()
        dest = _folder / (src.relative_to(ROOT) if src.is_relative_to(ROOT) else src.name)
        if dest.exists():                       # gia' salvato in questa esecuzione: vale la prima copia
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if move:
            shutil.move(str(src), str(dest))
        elif src.is_dir():
            shutil.copytree(src, dest)
        else:
            shutil.copy2(src, dest)
        print(f"versione precedente di {src.name} {'spostata' if move else 'copiata'} in {dest}", flush=True)
