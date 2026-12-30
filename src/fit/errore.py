"""L'errore che il fit riduce:  spettro / tetto + sincronia / tetto + penalita'.

Il tetto e' l'errore tra due gruppi di persone vere (le due meta' del train): 1 significa "sbaglio quanto un gruppo
sbaglia a prevedere l'altro". Non e' la distanza dal modello vero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..misure import sincronia, spettro

TETTO_MINIMO = dict(spettro=1e-3, sincronia=1e-6)          # con dati finti senza differenze il tetto sarebbe ~0


@dataclass
class Bersaglio:
    log_psd: torch.Tensor        # (F, C)
    eccesso: torch.Tensor        # (F, coppie)
    pesi: torch.Tensor           # (F,)
    coppie: tuple
    n_epoche: np.ndarray
    tetto_spettro: float
    tetto_sincronia: float


def tetti(meta_a, meta_b, freqs) -> tuple[float, float]:
    w = spettro.pesi(freqs)
    i, j = sincronia.coppie(meta_a.log_psd.shape[1])
    s = float(w @ ((meta_a.log_psd - meta_b.log_psd) ** 2).mean(1))
    y = float(w @ ((meta_a.eccesso[:, i, j] - meta_b.eccesso[:, i, j]) ** 2).mean(1))
    return max(s, TETTO_MINIMO["spettro"]), max(y, TETTO_MINIMO["sincronia"])


def bersaglio(gruppo, freqs, tetto: tuple, device: str = "cpu") -> Bersaglio:
    t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=device)
    i, j = sincronia.coppie(gruppo.log_psd.shape[1])
    return Bersaglio(t(gruppo.log_psd), t(gruppo.eccesso[:, i, j]), t(spettro.pesi(freqs)), (i, j), gruppo.n_epoche,
                     float(tetto[0]), float(tetto[1]))


def fondo_massimo(b: Bersaglio) -> float:
    """Il fondo di misura si SOMMA a ogni canale (per 1 - 1/n_canali, con il riferimento medio), quindi non puo'
    superare la potenza piu' piccola misurata; margine del 10%. In log. Senza questo limite il fit puo' coprire il modello col fondo: guadagno ~0, gradiente nullo, fit fermo."""
    nc = b.log_psd.shape[1]
    return float(b.log_psd.min()) + float(np.log(nc / (nc - 1.0))) + 0.1


def errori(log_psd, eccesso, b: Bersaglio):
    """(errore di spettro, errore di sincronia), pesati in frequenza e non ancora divisi per il tetto."""
    s = (b.pesi * ((log_psd - b.log_psd) ** 2).mean(1)).sum()
    y = (b.pesi * ((eccesso[:, b.coppie[0], b.coppie[1]] - b.eccesso) ** 2).mean(1)).sum()
    return s, y
