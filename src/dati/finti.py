"""Dati finti con verita' nota, per provare il codice.

Si parte da un modello con parametri scelti; per ogni soggetto si estraggono epoche in frequenza (vettori complessi
gaussiani con il cross-spettro del modello) e si calcolano le misure COME sui dati veri: la parte fasulla della
sincronia compare quindi da sola.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..misure import spettro
from ..modello import osservazione
from ..modello.parametri import Parametri
from ..modello.rete import Rete, staccati
from .estrazione import salva

VERITA = dict(wc=dict(G=1.0, spinta=2.5, scala_tempo=0.4, beta=0.3), jr=dict(G=20.0, spinta=450.0, scala_tempo=1.0, beta=0.3))


def modello_vero(rete: Rete, nodo: str, seed: int = 70, **cambi):
    """Parametri veri con differenze tra regioni. Ritorna (Parametri, valori fisici) di una rete stabile."""
    ini = dict(VERITA[nodo], guadagno=1.0, fondo=1e-9, **cambi)
    par = Parametri(rete.nodo, rete.Cn.cpu().numpy(), dict(beta="uno", spinta="regione", scala_tempo="regione",
                    rumore="regione"), ini, seed=seed, device=rete.device)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for k, sd in (("sc_spinta", 0.05), ("sc_scala_tempo", 0.1), ("sc_rumore", 0.3)):
            par.p[k] += torch.as_tensor(rng.normal(0, sd, rete.n), device=rete.device)
    for _ in range(30):
        f = staccati(par.fisici())
        rete.azzera()
        if rete.stabile(f):
            return par, f
        with torch.no_grad():                                # instabile: si indebolisce la rete
            par.p["log_G"] -= 0.3
    raise RuntimeError("non trovo parametri veri stabili")


def genera(percorso, rete: Rete, fisici: dict, n_soggetti: int = 24, n_epoche: int = 230, seed: int = 69,
           sd_guadagno: float = 0.2):
    """Scrive il file dei dati finti nello stesso formato di LEMON."""
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        rete.azzera()
        Sx = rete.spettro_sensori(fisici)
        potenza = torch.diagonal(Sx, dim1=1, dim2=2).real.mean().item()
        fondo = torch.tensor(np.log(0.02 * potenza), dtype=torch.float64)
        lp, coh = osservazione.osserva(Sx, torch.tensor(0.0, dtype=torch.float64), fondo)
    d = np.exp(0.5 * lp.cpu().numpy())
    T = coh.cpu().numpy() * d[:, :, None] * d[:, None, :]
    val, vec = np.linalg.eigh(T)
    radice = vec * np.sqrt(np.clip(val, 0, None))[:, None, :]          # T = radice radice^H
    nf, nc = lp.shape
    soggetti = []
    for _ in range(n_soggetti):
        g = np.exp(rng.normal(0, sd_guadagno))
        z = (rng.standard_normal((nf, nc, n_epoche)) + 1j * rng.standard_normal((nf, nc, n_epoche))) / np.sqrt(2)
        X = radice @ z
        S = g * X @ X.conj().transpose(0, 2, 1) / n_epoche
        C = spettro.coerenza(S)
        C[:, np.arange(nc), np.arange(nc)] = 0.0
        soggetti.append(dict(log_psd=np.log(np.real(np.einsum("fii->fi", S))), imcoh=np.abs(C.imag).astype(np.float32),
                             recoh=C.real.astype(np.float32), n_epochs=n_epoche))
    percorso = Path(percorso)
    salva(percorso, soggetti, [f"finto{i:03d}" for i in range(n_soggetti)], [f"Ch{i}" for i in range(nc)], rete.freqs)
    return percorso
