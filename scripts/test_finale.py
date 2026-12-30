"""Fase finale, UNA SOLA VOLTA: il modello completo migliore di ogni nodo sui soggetti di test mai visti."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import confronto, esperimento  # noqa: E402
from src.figure import fit as fig  # noqa: E402
from src.utili.contesto import Contesto, argomenti, leggi_config  # noqa: E402


def esegui(ctx, conferma: bool = False):
    if not conferma:
        raise SystemExit("il test si apre una volta sola: aggiungere --conferma-test")
    rep_file = ctx.run.cartella("test", "report") / "test.md"
    if rep_file.exists():
        raise SystemExit(f"il test di questa esecuzione e' gia' stato fatto: {rep_file}")
    dati = esperimento.apri_dati(ctx, apri_test=True)
    tetto = confronto.tetto_dati(dati["meta_a"], dati["meta_b"], dati["freqs"])
    righe = []
    for nodo in ctx.cfg["nodi"]:
        res = esperimento.esegui_variante(ctx, nodo, "completo", ctx.cfg["modello"], ctx.cfg["fit"], dati)
        if not res:
            continue
        rete = esperimento.prepara_rete(ctx, nodo, ctx.cfg["modello"], dati["freqs"])
        par = esperimento.carica_parametri(ctx, rete, ctx.cfg["modello"], res[0])
        m, vett = confronto.valuta(rete, par, dati["test"], dati["freqs"], dati["tetto"], res[0]["temperatura"])
        esito = confronto.realistico(m, tetto, ctx.cfg["soglie"])
        righe.append(dict(nodo=nodo, **m, **{f"ok_{k}": v for k, v in esito.items()}))
        import numpy as np
        f = ctx.run.cartella("test", "grezzi") / f"{nodo}.npz"
        z = dict(np.load(res[0]["vettori"]))
        z.update(log_psd_val=vett["log_psd"], eccesso_val=vett["eccesso"])
        np.savez(f, **z)
        fig.figura_fit(ctx.run.cartella("test", "figure") / f"{nodo}.png", dati["freqs"], dati["test"],
                       dict(res[0], vettori=str(f)), f"{nodo.upper()} sul TEST")
        ctx.run.registra("test", nodo, f"punteggio test {m['punteggio']:.3g}")
    rep = ["# Test finale", "", confronto.tabella(righe, ["nodo", "punteggio", "fattore_spettro", "mappa_alfa", "forza_sincronia",
                                                         "picchi_canali", "ok_spettro", "ok_sincronia", "ok_picco"]), ""]
    rep_file.write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    ap = argomenti(__doc__)
    ap.add_argument("--conferma-test", action="store_true")
    a = ap.parse_args()
    esegui(Contesto(leggi_config(a.config, a.prova)), a.conferma_test)
