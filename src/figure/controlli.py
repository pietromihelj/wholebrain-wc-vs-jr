"""Figure dei controlli del codice."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figura_parte_fasulla(percorso, righe: list):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for re in sorted({r["re"] for r in righe}):
        sel = [r for r in righe if r["re"] == re]
        ax.loglog([r["epoche"] for r in sel], [r["formula"] for r in sel], "-", label=f"formula, Re C = {re}")
        ax.loglog([r["epoche"] for r in sel], [r["misurato"] for r in sel], "ko", ms=4)
    ax.set_xlabel("epoche N")
    ax.set_ylabel("|Im C| con sincronia vera nulla")
    ax.set_title("Parte fasulla: i punti (misurati) devono stare sulle linee (formula)", loc="left")
    ax.legend(frameon=False)
    fig.savefig(percorso, dpi=110)
    plt.close(fig)


def figura_spettri(percorso, freqs, casi: dict, titolo: str):
    """`casi`: {nome del riquadro: {etichetta: potenza (F,)}}."""
    fig, ax = plt.subplots(1, len(casi), figsize=(6 * len(casi), 4.5), constrained_layout=True, squeeze=False)
    for a, (nome, curve) in zip(ax[0], casi.items()):
        for (lab, p), stile in zip(curve.items(), ("-", "--", ":")):
            a.semilogy(freqs, np.asarray(p), stile, lw=2, label=lab)
        a.set_title(nome, loc="left")
        a.set_xlabel("Hz")
        a.legend(frameon=False)
    fig.suptitle(titolo)
    fig.savefig(percorso, dpi=110)
    plt.close(fig)
