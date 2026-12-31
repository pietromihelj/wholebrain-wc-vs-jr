"""Fase `ablazioni`: si toglie (o si aggiunge) una componente, si rifa il fit con lo stesso budget, si confronta."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import ablazioni, confronto, esperimento, parallelo, piano  # noqa: E402
from src.figure import analisi as fig  # noqa: E402
from src.utili.contesto import da_riga_di_comando  # noqa: E402


def esegui(ctx):
    dati = esperimento.apri_dati(ctx)
    cfg = ctx.cfg
    tutte = ablazioni.varianti(cfg["modello"], cfg.get("ablazioni") or [], cfg.get("varianti"))
    for nodo in cfg["nodi"]:
        parallelo.avvia(ctx, piano.lavori(cfg, "ablazioni", nodo))
        pieno = esperimento.esegui_variante(ctx, nodo, "completo", cfg["modello"], cfg["fit"], dati, fase="ablazioni")
        if not pieno:
            continue
        sp, affidabile = esperimento.spread(pieno)
        base = pieno[0]["validazione"]
        media = float(np.mean(esperimento.migliori_per_ripetizione(pieno)))
        righe = [dict(variante="completo", **dict(base, punteggio=media), differenza=0.0, serve="-")]
        for nome, mod in tutte.items():
            res = esperimento.esegui_variante(ctx, nodo, nome, mod, cfg["fit"], dati, fase="ablazioni")
            if not res:
                continue
            # si confrontano le MEDIE dei migliori: scegliere il migliore di tre contro uno solo favorirebbe il completo
            altra = float(np.mean(esperimento.migliori_per_ripetizione(res)))
            sd, ok = esperimento.spread(res)
            soglia = max([x for x, buona in ((sp, affidabile), (sd, ok)) if buona] or [sp, sd])
            d = altra - media
            serve = "si" if d > soglia else ("meglio senza" if d < -soglia else "no")
            if not (affidabile and ok):
                serve += " (da confermare)"
            righe.append(dict(variante=nome, **dict(res[0]["validazione"], punteggio=altra), differenza=d, serve=serve))
        fig.figura_ablazioni(ctx.run.cartella("ablazioni", "figure") / f"{nodo}.png", righe, nodo.upper())
        rep = [f"# Ablazioni {nodo.upper()} (validazione)", "",
               f"`punteggio` = media dei migliori di ogni ripetizione (le altre colonne sono della soluzione migliore).", "",
               f"`serve` = togliendola il punteggio peggiora piu' di quanto oscilla da solo ({sp:.3g}). `da confermare` = "
               "l'ablazione ha una sola ripetizione: per confermare, aumentare `ripetizioni` per quella variante.", "",
               confronto.tabella(righe, ["variante", "punteggio", "differenza", "serve", "fattore_spettro", "mappa_alfa",
                                         "forza_sincronia", "picchi_canali", "parametri", "aic", "bic"]), ""]
        (ctx.run.cartella("ablazioni", "report") / f"{nodo}.md").write_text("\n".join(rep), encoding="utf-8")
        ctx.run.registra("ablazioni", nodo, ", ".join(r["variante"] for r in righe if r["serve"].startswith("si")) or "nessuna serve")
        print("\n".join(rep))


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
