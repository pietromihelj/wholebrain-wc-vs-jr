"""Fase `ablazioni`: si toglie (o si aggiunge) una componente, si rifa il fit con lo stesso budget, si confronta."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import ablazioni, confronto, esperimento  # noqa: E402
from src.figure import analisi as fig  # noqa: E402
from src.utili.contesto import da_riga_di_comando  # noqa: E402


def esegui(ctx):
    dati = esperimento.apri_dati(ctx)
    cfg = ctx.cfg
    tutte = ablazioni.varianti(cfg["modello"], cfg.get("ablazioni") or [], cfg.get("varianti"))
    for nodo in cfg["nodi"]:
        pieno = esperimento.esegui_variante(ctx, nodo, "completo", cfg["modello"], cfg["fit"], dati)
        if not pieno:
            continue
        sp = esperimento.spread(pieno)
        base = pieno[0]["validazione"]
        righe = [dict(variante="completo", **base, differenza=0.0, serve="-")]
        for nome, mod in tutte.items():
            res = esperimento.esegui_variante(ctx, nodo, nome, mod, cfg["fit"], dati)
            if not res:
                continue
            m = res[0]["validazione"]
            soglia = max(sp, esperimento.spread(res))
            d = m["punteggio"] - base["punteggio"]
            righe.append(dict(variante=nome, **m, differenza=d, serve="si" if d > soglia else ("meglio senza" if d < -soglia else "no")))
        fig.figura_ablazioni(ctx.run.cartella("ablazioni", "figure") / f"{nodo}.png", righe, nodo.upper())
        rep = [f"# Ablazioni {nodo.upper()} (validazione)", "",
               f"`serve` = togliendola il punteggio peggiora piu' di quanto variano le partenze ({sp:.3g}).", "",
               confronto.tabella(righe, ["variante", "punteggio", "differenza", "serve", "fattore_spettro", "mappa_alfa",
                                         "forza_sincronia", "picchi_canali", "parametri", "aic", "bic"]), ""]
        (ctx.run.cartella("ablazioni", "report") / f"{nodo}.md").write_text("\n".join(rep), encoding="utf-8")
        ctx.run.registra("ablazioni", nodo, ", ".join(r["variante"] for r in righe if r["serve"] == "si") or "nessuna serve")
        print("\n".join(rep))


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
