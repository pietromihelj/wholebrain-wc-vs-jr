"""Studio attorno all'ottimo: (1) si varia UN parametro con gli altri fissi; (2) si riparte da li' con LM e si guarda
se il fit torna indietro o se gli altri compensano."""
from __future__ import annotations

import warnings

import numpy as np
import torch

from ..fit import limiti as lim, lm
from ..modello.rete import staccati
from . import confronto
from .esperimento import bersaglio_di, carica_parametri


def _cambia(fisici: dict, nome: str, fattore: float) -> dict:
    f = dict(fisici, costanti=dict(fisici["costanti"]))
    if nome in f["costanti"]:
        f["costanti"][nome] = f["costanti"][nome] * fattore
    else:
        f[nome] = f[nome] * fattore
        if nome == "beta":
            f[nome] = f[nome].clamp(0.0, 1.0)
    return f


class _Fissi:
    """Parametri con un valore fisico cambiato, per valutarli senza rifittare."""

    def __init__(self, par, fisici):
        self.p, self._f, self._par = par.p, fisici, par

    def fisici(self, temperatura=1.0):
        return self._f

    def n_liberi(self):
        return self._par.n_liberi()


def varia(ctx, rete, mod, risultato, nome: str, fattori, dati) -> list[dict]:
    par = carica_parametri(ctx, rete, mod, risultato)
    with torch.no_grad():
        base = staccati(par.fisici(risultato["temperatura"]))
    righe = []
    for x in fattori:
        rete.azzera()
        f = _cambia(base, nome, float(x))
        if not rete.stabile(f):
            righe.append(dict(fattore=float(x), stabile=False))
            continue
        rete.azzera()
        m, _ = confronto.valuta(rete, _Fissi(par, f), dati["train"], dati["freqs"], dati["tetto"])
        righe.append(dict(fattore=float(x), stabile=True, **{k: m[k] for k in (
            "punteggio", "fattore_spettro", "mappa_alfa", "forza_sincronia", "picco_globale_modello")}))
    return righe


def riparti(ctx, rete, mod, risultato, nome: str, fattore: float, cfg_fit: dict, passi: int, dati) -> dict:
    """Nuovo fit partendo dall'ottimo con `nome` moltiplicato per `fattore`."""
    par = carica_parametri(ctx, rete, mod, risultato)
    chiave = dict(G="log_G", spinta="log_spinta", scala_tempo="log_scala_tempo", beta="beta").get(nome, f"log_{nome}")
    if chiave not in par.p or (nome == "beta" and par.livelli["beta"] != "uno"):
        return {}
    with torch.no_grad():
        if nome == "beta":
            v = float(torch.sigmoid(par.p["beta"])) * fattore
            v = min(max(v, 1e-3), 1 - 1e-3)
            par.p["beta"].fill_(float(np.log(v / (1 - v))))
        else:
            par.p[chiave] += float(np.log(fattore))
    b = bersaglio_di(cfg_fit, dati, "train", rete.device)
    T = risultato["temperatura"]
    extra = (cfg_fit["peso_regioni"], cfg_fit["peso_limiti"], lim.intervalli(ctx.cfg["limiti"], rete.nodo.NOME))
    try:
        lm.fit(rete, par, b, passi, extra=extra, temperatura=T, lotto=cfg_fit["jacobiana"]["lotto"],
               precisione=cfg_fit["jacobiana"]["precisione"])
    except RuntimeError as e:
        if lm.guasto(e):
            raise
        warnings.warn(f"nuovo fit da {nome} x {fattore}: {e}")
        return {}
    m, _ = confronto.valuta(rete, par, dati["train"], dati["freqs"], dati["tetto"], T)
    with torch.no_grad():
        v = par.fisici(T)
        valore = v["costanti"][nome] if nome in v["costanti"] else v[nome]
    return dict(fattore_di_partenza=fattore, punteggio=m["punteggio"], valore_finale=float(valore.mean()))
