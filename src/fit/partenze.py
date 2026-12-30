"""Molti punti di partenza, sparsi su tutto l'intervallo, con parametri uguali in tutte le regioni.

Si prova una griglia sparsa (Sobol) di G, spinta, scala temporale e beta; per ogni punto si aggiustano guadagno e
fondo. Poi si prende il migliore stabile di ogni fascia di scala temporale, a giro, fino al numero richiesto.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc

from ..modello.parametri import Parametri
from ..modello.rete import staccati
from .errore import errori, fondo_massimo

FASCE = 5


def valuta_punto(rete, bersaglio, fisici, pesi_err):
    """(punteggio, guadagno, fondo) del punto, ottimizzando solo guadagno e fondo."""
    with torch.no_grad():
        Sx = rete.spettro_sensori(fisici)
        potenza = torch.diagonal(Sx, dim1=1, dim2=2).real.mean(1).clamp_min(1e-300)
        g0 = float((bersaglio.pesi * (bersaglio.log_psd.mean(1) - torch.log(potenza))).sum())
        t = lambda x: torch.tensor(float(x), dtype=torch.float64, device=rete.device)

        tetto_fondo = fondo_massimo(bersaglio)
        limita = lambda x: (float(np.clip(x[0], g0 - 6.0, g0 + 6.0)), float(min(x[1], tetto_fondo)))

        def costo(x):
            x = limita(x)
            s, y = errori(*rete.osserva(Sx, t(x[0]), t(x[1]), bersaglio.n_epoche), bersaglio)
            v = float(pesi_err[0] * s / bersaglio.tetto_spettro + pesi_err[1] * y / bersaglio.tetto_sincronia)
            return v if math.isfinite(v) else 1e12

        x0 = np.array([g0, tetto_fondo - 1.0])
        r = minimize(costo, x0, method="Nelder-Mead", options=dict(maxiter=60, xatol=1e-2, fatol=1e-3,
                     initial_simplex=[x0, x0 + [1.0, 0.0], x0 - [0.0, 1.0]]))
    lg, lf = limita(r.x)
    return float(r.fun), float(math.exp(lg / 2)), float(math.exp(lf))


def esplora(rete, bersaglio, livelli, intervalli: dict, n_punti: int, n_partenze: int, pesi_err=(1.0, 1.0),
            seed: int = 69, avanzamento=None) -> list[dict]:
    """`intervalli`: {G: [lo, hi], spinta: [lo, hi], scala_tempo: [lo, hi]} (larghi, solo per esplorare)."""
    U = qmc.Sobol(4, seed=seed, scramble=True).random(n_punti)
    g_hi, (p_lo, p_hi), (k_lo, k_hi) = intervalli["G"][1], intervalli["spinta"], intervalli["scala_tempo"]
    Cn = rete.Cn.cpu().numpy()
    trovati = []
    for n, u in enumerate(U):
        ini = dict(G=g_hi * 10.0 ** (-4.0 * (1.0 - u[0])), spinta=max(p_lo, 1e-3) + (p_hi - p_lo) * (0.02 + 0.98 * u[1]),
                   scala_tempo=k_lo * (k_hi / k_lo) ** u[2], beta=0.6 * u[3], guadagno=1.0, fondo=1e-6)
        piatti = dict(G=livelli.get("G", "uno"), beta="zero" if livelli.get("beta") == "zero" else "uno",
                      spinta="uno", scala_tempo="uno", rumore="uno", costanti="fisso")
        try:
            rete.azzera()
            par = Parametri(rete.nodo, Cn, piatti, ini, device=rete.device)
            punteggio, g, fondo = valuta_punto(rete, bersaglio, staccati(par.fisici()), pesi_err)
            trovati.append(dict(ini, punteggio=punteggio, guadagno=g, fondo=fondo))
        except RuntimeError:
            pass
        if avanzamento:
            avanzamento((n + 1) / n_punti)
    bordi = k_lo * (k_hi / k_lo) ** (np.arange(FASCE + 1) / FASCE)
    code = [sorted((c for c in trovati if lo <= c["scala_tempo"] <= hi), key=lambda c: c["punteggio"])
            for lo, hi in zip(bordi[:-1], bordi[1:])]
    scelti = []
    while len(scelti) < n_partenze and any(code):
        for z, coda in enumerate(code):
            while coda and len(scelti) < n_partenze:
                c = coda.pop(0)
                par = Parametri(rete.nodo, Cn, dict(G=livelli.get("G", "uno"), beta="uno"), c, device=rete.device)
                rete.azzera()
                if rete.stabile(staccati(par.fisici())):
                    scelti.append(dict(c, fascia=z))
                    break
    return scelti
