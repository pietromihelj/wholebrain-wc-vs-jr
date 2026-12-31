"""Fase `bacini`: partenze indipendenti portate fino in fondo, SENZA selezione. Quante arrivano in ogni soluzione?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import bacini, confronto, esperimento, piano  # noqa: E402
from src.figure import analisi as fig  # noqa: E402
from src.fit import imbuto, limiti as lim, lm  # noqa: E402
from src.utili import monitor  # noqa: E402
from src.utili.contesto import da_riga_di_comando  # noqa: E402
from src.utili.esecuzioni import impronta  # noqa: E402


def esegui(ctx):
    dati = esperimento.apri_dati(ctx)
    cfg, c = ctx.cfg, ctx.cfg["bacini"]
    mod, cfg_fit = cfg["modello"], cfg["fit"]
    for nodo in cfg["nodi"]:
        dove = ctx.run.cartella("bacini", "grezzi") / f"{nodo}_{impronta([c['passi']])}"     # piu' partenze: si aggiungono
        dove.mkdir(parents=True, exist_ok=True)
        rete = esperimento.prepara_rete(ctx, nodo, mod, dati["freqs"])
        b = esperimento.bersaglio_di(cfg_fit, dati, "train", rete.device)
        intervalli = lim.intervalli(cfg["limiti"], nodo)
        extra = (cfg_fit["peso_regioni"], cfg_fit["peso_limiti"], intervalli)
        opz = cfg_fit["jacobiana"]
        diario = monitor.Diario(ctx.run.cartella_base, piano.lavoro(cfg, "bacini", nodo, "bacini"), dove)
        rng, errori = np.random.default_rng(cfg["seme"] + 7), []
        n = int(c["partenze"])
        for k in range(n):
            # la partenza si genera sempre (il sorteggio deve restare uguale), il fit solo se manca
            par = imbuto.partenza(rete, b, esperimento.livelli(mod), cfg["esplorazione"][nodo], rng, esperimento.n_tipi(mod))
            uscita = dove / f"partenza_{k:04d}.json"
            if par is None or uscita.exists():
                continue
            try:
                rete.azzera()
                lm.fit(rete, par, b, c["passi"], extra=extra, lotto=opz["lotto"], precisione=opz["precisione"],
                       traccia=lambda i, costo, mu: diario.scrivi(passo=i + 1, di_passi=c["passi"], errore_ora=costo))
                r = lm.residui(rete, par, b, extra=extra)
            except RuntimeError as e:
                if lm.guasto(e):
                    raise
                diario.nota(f"partenza {k}: {e}")
                continue
            esperimento.salva_soluzione(uscita, rete, dict(par=par, temperatura=1.0, errore=float(r @ r), passi=c["passi"]),
                                        dati, intervalli, 0)
            errori.append(float(r @ r))
            diario.scrivi(True, frazione=(k + 1) / n, migliore=min(errori), errori_partenze=errori,
                          resta_s=diario.s.get("trascorso_s", 0.0) / (k + 1) * (n - k - 1))
        res = esperimento.leggi_variante(dove)
        if not res:
            diario.fine("fallito")
            continue
        a = bacini.analizza(res, dati["freqs"], dati["tetto"])
        fig.figura_bacini(ctx.run.cartella("bacini", "figure") / f"{nodo}.png", a, nodo.upper(), con_quote=True)
        rep = [f"# Bacini {nodo.upper()}: {len(res)} partenze indipendenti", "",
               f"Ottimi diversi: {a['n_ottimi']} (EEG diversi: {a['n_eeg_diversi']}).", "",
               confronto.tabella(a["ottimi"], ["ottimo", "partenze", "bacino", "punteggio_train", "punteggio_validazione"]), ""]
        (ctx.run.cartella("bacini", "report") / f"{nodo}.md").write_text("\n".join(rep), encoding="utf-8")
        diario.fine(migliore=res[0]["errore_fit"], errore_validazione=res[0]["validazione"]["punteggio"])
        print(f"{nodo}: {a['n_ottimi']} ottimi da {len(res)} partenze")


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
