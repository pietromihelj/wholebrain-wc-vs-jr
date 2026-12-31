"""Un solo fit in un processo suo (usato da parallelo.py): config, fase, nodo, id del lavoro."""
from __future__ import annotations

import json
import sys

from ..utili.contesto import Contesto
from . import esperimento, piano


def main(config: str, fase: str, nodo: str, identita: str):
    with open(config, encoding="utf-8") as f:
        ctx = Contesto(json.load(f))
    lavoro = next(x for x in piano.lavori(ctx.cfg, fase, nodo) if x["id"] == identita)
    esperimento.una_ripetizione(ctx, lavoro, esperimento.apri_dati(ctx))


if __name__ == "__main__":
    main(*sys.argv[1:])
