"""Figure di ablazioni, bacini e studio attorno all'ottimo."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figura_ablazioni(percorso, righe: list, titolo: str):
    nomi = [r["variante"] for r in righe]
    fig, ax = plt.subplots(1, 3, figsize=(16, 0.4 * len(nomi) + 3), constrained_layout=True, sharey=True)
    for a, (k, t) in zip(ax, (("punteggio", "punteggio (basso = meglio)"), ("fattore_spettro", "fattore di errore dello spettro"),
                              ("mappa_alfa", "mappa di sincronia alfa (alto = meglio)"))):
        a.barh(nomi, [r[k] for r in righe], color=["#1d1d1d" if n == "completo" else "#4a6fa5" for n in nomi])
        a.set_title(t, loc="left")
    ax[0].invert_yaxis()
    fig.suptitle(f"{titolo}. Una componente serve se, tolta, il modello peggiora rispetto a `completo`.")
    fig.savefig(percorso, dpi=110)
    plt.close(fig)


def figura_bacini(percorso, analisi: dict, titolo: str, con_quote: bool = False):
    """`con_quote`: solo per partenze indipendenti (fase `bacini`) la quota per ottimo misura il bacino."""
    fig, ax = plt.subplots(1, 3 if con_quote else 2, figsize=(16, 4.5), constrained_layout=True)
    for a, (M, t) in zip(ax, ((analisi["D_eeg"], "distanza tra gli EEG"), (analisi["D_par"], "distanza tra i parametri"))):
        im = a.imshow(M, cmap="magma")
        a.set_title(t, loc="left")
        a.set_xlabel("partenza")
        fig.colorbar(im, ax=a)
    if con_quote:
        ax[2].bar([r["ottimo"] for r in analisi["ottimi"]], [r["bacino"] for r in analisi["ottimi"]], color="#4a6fa5")
        ax[2].set_title("quota di partenze per ottimo", loc="left")
    fig.suptitle(f"{titolo}. Scuro nel primo e chiaro nel secondo = parametri diversi che danno lo stesso EEG.")
    fig.savefig(percorso, dpi=110)
    plt.close(fig)


def figura_attorno(percorso, studi: dict, titolo: str):
    if not studi:
        return
    misure = ("punteggio", "fattore_spettro", "mappa_alfa", "picco_globale_modello")
    fig, ax = plt.subplots(len(studi), len(misure), figsize=(4 * len(misure), 2.8 * len(studi)), constrained_layout=True,
                           squeeze=False)
    for riga, (nome, dati) in zip(ax, studi.items()):
        x = [d["fattore"] for d in dati]
        for a, k in zip(riga, misure):
            a.plot(x, [d.get(k, np.nan) for d in dati], "o-", color="#c4420f")
            a.axvline(1.0, color="k", lw=0.8, ls="--")
            a.set_title(f"{nome}: {k}", loc="left")
            a.set_xlabel("moltiplicatore")
    fig.suptitle(f"{titolo}. Si varia un parametro, gli altri fissi all'ottimo (linea tratteggiata). Buchi = rete instabile.")
    fig.savefig(percorso, dpi=110)
    plt.close(fig)
