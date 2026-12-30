"""A schermo restano le barre e gli errori che FERMANO il codice. Tutto il resto va in results/log/avvisi.log:
`warnings` di Python/numpy, messaggi `logging` (da WARNING in su) ed errori non bloccanti (registrati con `warnings.warn`).
Un errore bloccante resta a schermo e viene anche copiato nel file, per ritrovarlo dopo una corsa notturna.

Basta `import src` (lo fa `src/__init__.py`), quindi vale anche per i processi paralleli.
Non passa di qui cio' che le librerie in C scrivono direttamente sul terminale.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

LOG = Path(__file__).resolve().parents[2] / "results/log/avvisi.log"


def write(text: str) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:           # append: piu' processi scrivono nello stesso file
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} {Path(sys.argv[0]).name} {text}\n")
    except OSError:
        pass                                                 # un log non scrivibile non deve fermare il calcolo


def _show_warning(message, category, filename, lineno, file=None, line=None):
    write(f"{filename}:{lineno}: {category.__name__}: {message}")


class _Handler(logging.Handler):
    def emit(self, record):
        write(f"{record.name}: {record.levelname}: {record.getMessage()}")


def _blocking_error(etype, value, tb):
    write("ERRORE BLOCCANTE\n" + "".join(traceback.format_exception(etype, value, tb)).rstrip())
    _previous_hook(etype, value, tb)                         # a schermo come sempre


warnings.showwarning = _show_warning
if not any(isinstance(h, _Handler) for h in logging.getLogger().handlers):
    logging.getLogger().addHandler(_Handler(level=logging.WARNING))
_previous_hook = sys.excepthook
sys.excepthook = _blocking_error
