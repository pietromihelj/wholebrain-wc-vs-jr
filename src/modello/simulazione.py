"""Simulazione completa NON lineare con ritardi (Heun stocastico): serve a controllare la formula lineare."""
from __future__ import annotations

import numpy as np
import torch

from ..misure import spettro
from .rete import Rete, staccati


def simula(rete: Rete, fisici: dict, durata_s: float = 100.0, dt: float = 1e-3, scala_rumore: float = 1e-3,
           scarta_s: float = 2.0, decimazione: int = 4, seed: int = 69):
    """Segnale alle regioni (n, n_campioni) e frequenza di campionamento. `scala_rumore` piccola tiene la rete
    nel regime in cui la formula vale (le potenze vanno poi divise per scala_rumore^2)."""
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        f = staccati(fisici)
        ctx = rete.contesto(f)
        v = rete.punto_fisso(ctx)
        y = rete.nodo.stato_iniziale(v, ctx)
    WE, WI = ctx["WE"].cpu().numpy(), ctx["WI"].cpu().numpy()
    c = {k: x.cpu().numpy() for k, x in ctx.items() if k not in ("WE", "WI")}
    k = f["scala_tempo"].cpu().numpy()
    sigma = rete.nodo.rumore_simulazione(f["rumore"].cpu().numpy(), c) * scala_rumore
    ritardi = np.maximum(1, np.rint(rete.tau.cpu().numpy() / dt).astype(int))
    lung = ritardi.max() + 1
    memoria = np.tile(rete.nodo.uscita(y, c), (lung, 1))
    colonne = np.arange(rete.n)
    n_passi, n_via = int(round(durata_s / dt)), int(round(scarta_s / dt))
    out = np.empty((rete.n, (n_passi - n_via) // decimazione))
    j = 0

    def arrivi(passo):
        passato = memoria[(passo - ritardi) % lung, colonne]          # (i, j): uscita di j ritardata verso i
        return (WE * passato).sum(1), (WI * passato).sum(1)

    for passo in range(n_passi):
        e0, i0 = arrivi(passo)
        kick = np.zeros_like(y)
        kick[:, rete.nodo.STATO_RUMORE] = sigma * np.sqrt(dt) * rng.standard_normal(rete.n)
        d0 = rete.nodo.deriva(y, e0, i0, k, c)
        yp = y + dt * d0 + kick
        memoria[passo % lung] = rete.nodo.uscita(y, c)
        e1, i1 = arrivi(passo + 1)
        y = y + 0.5 * dt * (d0 + rete.nodo.deriva(yp, e1, i1, k, c)) + kick
        if passo >= n_via and (passo - n_via) % decimazione == 0 and j < out.shape[1]:
            out[:, j] = rete.nodo.leggi(y, e1, c, rete.lettura)
            j += 1
    return out, 1.0 / (dt * decimazione)


def spettro_simulato(rete: Rete, fisici: dict, epoca_s: float = 2.0, scala_rumore: float = 1e-3, **kw):
    """Log-PSD agli elettrodi dalla simulazione, sulla griglia della rete e nella stessa scala della formula."""
    x, fs = simula(rete, fisici, scala_rumore=scala_rumore, **kw)
    L = rete.L.real.cpu().numpy()
    f, p = spettro.psd(L @ x, fs, int(round(epoca_s * fs)))
    idx = [int(np.argmin(np.abs(f - g))) for g in rete.freqs]
    return np.log(p[idx] / scala_rumore ** 2)
