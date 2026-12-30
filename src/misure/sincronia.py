"""Sincronia corretta: |coerenza immaginaria| meno la parte fasulla dovuta al numero finito di epoche.

Con N epoche e sincronia vera nulla la stima di Im C oscilla attorno a zero con deviazione
    sd = sqrt((1 - Re C^2) / (2 N))
e il suo modulo vale in media  b = sd * sqrt(2/pi)  (la parte fasulla). Si confronta l'ECCESSO x - b,
calcolato nello stesso modo su dati e modello. Le funzioni accettano numpy o torch (argomento `xp`).
"""
from __future__ import annotations

import math

import numpy as np

QUANTILI = (0.1, 0.3, 0.5, 0.7, 0.9)


def incertezza(re, n, xp=np):
    return xp.sqrt(xp.clip(1.0 - re ** 2, 2e-6, None) / (2.0 * n))


def parte_fasulla(re, n, xp=np):
    return incertezza(re, n, xp) * math.sqrt(2.0 / math.pi)


def eccesso_dati(imcoh: np.ndarray, recoh: np.ndarray, n_epoche: np.ndarray) -> np.ndarray:
    """(F, C, C): media sui soggetti di x - b. `imcoh` e `recoh`: (S, F, C, C); ogni soggetto ha il suo N."""
    n = np.asarray(n_epoche, float)[:, None, None, None]
    out = (imcoh - parte_fasulla(recoh, n)).mean(axis=0)
    i = np.arange(out.shape[-1])
    out[..., i, i] = 0.0
    return out


def eccesso_modello(mu, re, n_epoche, torch):
    """Eccesso che lo STESSO stimatore vedrebbe nel modello: E|X| - b, con X ~ N(mu, sd^2).
    `mu` = |Im C| vera del modello, `re` = parte reale, `n_epoche` = tensore di quantili del gruppo."""
    out = 0.0
    for n in n_epoche:
        sd = incertezza(re, n, torch)
        atteso = sd * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * (mu / sd) ** 2) + mu * torch.erf(mu / (sd * math.sqrt(2.0)))
        out = out + atteso - sd * math.sqrt(2.0 / math.pi)
    out = out / len(n_epoche)
    return out * (1.0 - torch.eye(mu.shape[-1], dtype=out.dtype, device=out.device))


def coppie(n_ch: int):
    """Indici delle coppie di canali (triangolo superiore)."""
    return np.triu_indices(n_ch, 1)
