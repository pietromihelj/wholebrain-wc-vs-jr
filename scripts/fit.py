"""Fase `fit`: modello completo per ogni nodo (molte partenze), ottimi e bacini, iperparametri in validazione."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import bacini, confronto, esperimento  # noqa: E402
from src.figure import analisi as fig_analisi, fit as fig_fit  # noqa: E402
from src.utili.contesto import da_riga_di_comando, unisci  # noqa: E402

COLONNE = ["variante", "punteggio", "fattore_spettro", "fattore_spettro_globale", "mappa_alfa", "mappa_media",
           "forza_sincronia", "picchi_canali", "parametri", "aic", "bic"]


def riga(nome, r, **altro):
    return dict(variante=nome, **r["validazione"], **altro)


def selezione(ctx, nodo, dati) -> list:
    """Un iperparametro alla volta. Si consiglia il modello piu' semplice tra quelli che distano dal migliore meno
    di quanto variano le partenze."""
    righe = []
    for chiave, valori in (ctx.cfg.get("iperparametri") or {}).items():
        sezione, *resto = chiave.split(".")
        candidati = []
        for v in valori:
            cambio = v
            for k in reversed(resto):
                cambio = {k: cambio}
            mod, cfg_fit = ctx.cfg["modello"], ctx.cfg["fit"]
            if sezione == "modello":
                mod = unisci(mod, cambio)
            elif sezione == "fit":
                cfg_fit = unisci(cfg_fit, cambio)
            else:
                raise ValueError(f"iperparametro {chiave!r}: deve cominciare con `modello.` o `fit.`")
            res = esperimento.esegui_variante(ctx, nodo, f"{resto[-1]}_{v}", mod, cfg_fit, dati)
            if res:
                candidati.append(riga(f"{chiave} = {v}", res[0], spread=esperimento.spread(res), iperparametro=chiave))
        if candidati:
            migliore = min(candidati, key=lambda r: r["punteggio"])
            buoni = [r for r in candidati if r["punteggio"] <= migliore["punteggio"] + migliore["spread"]]
            min(buoni, key=lambda r: (r["parametri"], r["punteggio"]))["consigliato"] = "si"
            righe += candidati
    return righe


def esegui(ctx):
    dati = esperimento.apri_dati(ctx)
    tetto = confronto.tetto_dati(dati["meta_a"], dati["meta_b"], dati["freqs"])
    for nodo in ctx.cfg["nodi"]:
        res = esperimento.esegui_variante(ctx, nodo, "completo", ctx.cfg["modello"], ctx.cfg["fit"], dati)
        if not res:
            print(f"{nodo}: nessun fit riuscito (vedi results/log/avvisi.log)")
            continue
        migliore = res[0]
        esito = confronto.realistico(migliore["validazione"], tetto, ctx.cfg["soglie"])
        fig_fit.figura_fit(ctx.run.cartella("fit", "figure") / f"{nodo}_completo.png", dati["freqs"], dati["validazione"],
                           migliore, f"{nodo.upper()} modello completo, partenza {migliore['numero']}")
        b = bacini.analizza(res, dati["freqs"], dati["tetto"])
        fig_analisi.figura_bacini(ctx.run.cartella("fit", "figure") / f"{nodo}_bacini.png", b, nodo.upper())
        rep = [f"# Fit {nodo.upper()}: modello completo", "",
               f"Migliore sul train: partenza {migliore['numero']}. Realistico in validazione (soglie provvisorie): "
               + ", ".join(f"{k} {'si' if v else 'NO'}" for k, v in esito.items()),
               f"Tetto dei dati: fattore di spettro {tetto['fattore_spettro']:.3f}, mappa alfa {tetto['mappa_alfa']:.3f}.", "",
               "## Partenze (validazione, ordinate per punteggio sul train)", "",
               confronto.tabella([riga(f"partenza {r['numero']}", r) for r in res], COLONNE), "",
               f"## Ottimi: {b['n_ottimi']} (EEG diversi: {b['n_eeg_diversi']})", "",
               confronto.tabella(b["ottimi"], ["ottimo", "partenze", "bacino", "punteggio_train", "punteggio_validazione", "numeri"]), ""]
        if migliore["fuori_limiti"]:
            rep += ["## Fuori dai limiti (provvisori)", "", confronto.tabella(migliore["fuori_limiti"],
                    ["parametro", "regioni", "massimo", "valori"]), ""]
        if migliore["tipi"]:
            rep += ["## Tipi di regione", "", f"{ {k: v for k, v in migliore['tipi'].items() if k != 'nettezza'} }", ""]
        sel = selezione(ctx, nodo, dati)
        if sel:
            rep += ["## Iperparametri (validazione)", "",
                    confronto.tabella(sel, ["variante", "punteggio", "spread", "parametri", "aic", "bic", "consigliato"]), ""]
        (ctx.run.cartella("fit", "report") / f"{nodo}.md").write_text("\n".join(rep), encoding="utf-8")
        ctx.run.registra("fit", nodo, f"punteggio validazione {migliore['validazione']['punteggio']:.3g}")
        print(f"{nodo}: punteggio validazione {migliore['validazione']['punteggio']:.3g}, ottimi {b['n_ottimi']}")


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
