"""Piu' fit insieme sulla stessa GPU: un processo per fit, al massimo `in_parallelo` alla volta.

Il processo principale lancia i lavori non ancora finiti, aspetta, poi la fase li rilegge dai file come sempre.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from ..utili.esecuzioni import RADICE
from . import esperimento


def avvia(ctx, lavori: list[dict]):
    n = int(ctx.cfg.get("in_parallelo", 1))
    if n <= 1:
        return
    base = ctx.run.cartella_base / "monitor"
    (base / "log").mkdir(parents=True, exist_ok=True)
    (base / "config_lavori.json").write_text(json.dumps(ctx.cfg, default=str), encoding="utf-8")
    coda, visti = [], set()
    for x in lavori:                                    # due nomi con le stesse scelte = un fit solo
        dove = esperimento.cartella_variante(ctx, x["nodo"], x["nome"], x["mod"], x["cfg_fit"])
        chiave = (dove.name.rsplit("_", 1)[-1], x["nodo"], x["rip"])
        if chiave not in visti and not (dove / f"finita_r{x['rip']}.json").exists():
            visti.add(chiave)
            dove.mkdir(parents=True, exist_ok=True)
            coda.append(x)
    attivi, falliti = {}, []
    while coda or attivi:
        while coda and len(attivi) < n:
            x = coda.pop(0)
            log = open(base / "log" / f"{x['id']}.log", "a", encoding="utf-8")
            comando = [sys.executable, "-m", "src.analisi.lavoro", str(base / "config_lavori.json"), x["fase"], x["nodo"], x["id"]]
            attivi[x["id"]] = (subprocess.Popen(comando, cwd=RADICE, stdout=log, stderr=subprocess.STDOUT), log)
            print(f"avviato {x['id']} ({len(coda)} in coda)", flush=True)
        time.sleep(2)
        for nome, (p, log) in list(attivi.items()):
            if p.poll() is not None:
                log.close()
                del attivi[nome]
                if p.returncode:
                    falliti.append(nome)
                print(f"{'FALLITO' if p.returncode else 'finito'} {nome}", flush=True)
    if falliti:
        raise SystemExit(f"fit falliti: {', '.join(falliti)}. Vedi {base / 'log'}; rilanciando si riprende da dove erano.")
