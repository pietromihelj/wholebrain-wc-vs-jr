"""Figure del fit: spettro, mappe di sincronia, andamento dell'errore."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..misure import spettro


def figura_fit(percorso, freqs, gruppo, risultato, titolo: str):
    z = np.load(risultato["vettori"])
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    ax[0, 0].semilogy(freqs, np.exp(gruppo.log_psd).mean(1), "k", lw=2, label="dati")
    ax[0, 0].semilogy(freqs, np.exp(z["log_psd_val"]).mean(1), color="#c4420f", lw=2, label="modello")
    ax[0, 0].set_title("A  Spettro globale (validazione)", loc="left")
    ax[0, 0].set_xlabel("Hz")
    ax[0, 0].legend(frameon=False)
    ax[0, 1].plot(freqs, np.sqrt(((z["log_psd_val"] - gruppo.log_psd) ** 2).mean(1)), color="#4a6fa5")
    ax[0, 1].set_title("B  Errore dello spettro per frequenza, sui canali", loc="left")
    ax[0, 1].set_xlabel("Hz")
    h = z["storia"]
    if len(h):
        ax[0, 2].semilogy(h[:, 1], label="spettro / tetto")
        ax[0, 2].semilogy(h[:, 2], label="sincronia / tetto")
        ax[0, 2].legend(frameon=False)
    ax[0, 2].set_title("C  Errore durante il fit (train)", loc="left")
    alfa = spettro.maschera(freqs, "alfa")
    mappe = [("D  dati: sincronia alfa", gruppo.eccesso[alfa].mean(0)), ("E  modello", z["eccesso_val"][alfa].mean(0))]
    for a, (nome, m) in zip(ax[1], mappe):
        im = a.imshow(m, cmap="viridis")
        a.set_title(nome, loc="left")
        fig.colorbar(im, ax=a, shrink=0.8)
    i, j = np.triu_indices(gruppo.eccesso.shape[1], 1)
    ax[1, 2].scatter(mappe[0][1][i, j], mappe[1][1][i, j], s=6, color="#c4420f")
    ax[1, 2].set_title("F  coppie di canali: modello contro dati", loc="left")
    ax[1, 2].set_xlabel("dati")
    ax[1, 2].set_ylabel("modello")
    fig.suptitle(f"{titolo}. Il modello (arancio) deve sovrapporsi al nero; D ed E devono avere lo stesso disegno.")
    fig.savefig(percorso, dpi=110)
    plt.close(fig)
