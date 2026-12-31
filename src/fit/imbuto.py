"""Ricerca a imbuto con Levenberg-Marquardt.

1. Molte partenze a caso (stabili), pochi passi ciascuna; meta' con lo spettro lisciato, che allarga il bacino.
2. Le migliori continuano; poche arrivano in fondo, senza lisciatura.
3. Salti: si disturbano le migliori e si riottimizza, per passare al minimo vicino.
"""
from __future__ import annotations

import numpy as np
import torch

from ..modello.parametri import Parametri
from . import lm


def partenza(rete, b, livelli, esplorazione, rng) -> Parametri | None:
    """Una partenza stabile negli intervalli di esplorazione, col guadagno gia' allineato ai dati."""
    E = esplorazione
    for _ in range(200):
        u = rng.random(4)
        ini = dict(G=float(E["G"][1] * 10 ** (-3 * u[0])), spinta=float(E["spinta"][0] + u[1] * (E["spinta"][1] - E["spinta"][0])),
                   scala_tempo=float(E["scala_tempo"][0] * (E["scala_tempo"][1] / E["scala_tempo"][0]) ** u[2]),
                   beta=float(0.02 + 0.8 * u[3]), guadagno=1.0, fondo=1e-9)
        par = Parametri(rete.nodo, rete.Cn.cpu().numpy(), livelli, ini, 4, int(rng.integers(1_000_000)), rete.device)
        rete.azzera()
        try:
            if not rete.stabile(par.fisici()):
                continue
            with torch.no_grad():
                par.p["log_fondo"].fill_(-60.0)
                lp, _ = rete.osserva(rete.spettro_sensori(par.fisici()), par.p["log_guadagno2"], par.p["log_fondo"], b.n_epoche)
                par.p["log_guadagno2"] += torch.median(b.log_psd - lp)
                par.p["log_fondo"].fill_(float(b.log_psd.min()) - 2.0)
            if torch.isfinite(lm.residui(rete, par, b)).all():
                return par
        except RuntimeError:
            pass
    return None


def cerca(rete, b, livelli, esplorazione, intervalli, cfg_fit: dict, seed: int = 69, avanzamento=None) -> list[dict]:
    """Ritorna [{errore, passi, par}] dal migliore."""
    if livelli.get("beta") == "tipi":
        raise ValueError("fit.metodo lm non gestisce beta: tipi (serve la temperatura): usare adam")
    c = cfg_fit["imbuto"]
    extra = (cfg_fit["peso_regioni"], cfg_fit["peso_limiti"], intervalli)
    rng = np.random.default_rng(seed)

    def vai(par, passi, liscio):
        rete.azzera()
        try:
            fatti = [0]
            lm.fit(rete, par, b, passi, liscio=liscio, extra=extra, traccia=lambda i, *_: fatti.__setitem__(0, i + 1))
            r = lm.residui(rete, par, b, extra=extra)              # errore senza lisciatura
            return dict(errore=float(r @ r), passi=fatti[0], par=par, liscio=liscio > 0)
        except RuntimeError:
            return None

    def migliori(elenco, n):
        return sorted((x for x in elenco if x), key=lambda x: x["errore"])[:n]

    brevi = []
    for k in range(int(c["partenze"])):
        par = partenza(rete, b, livelli, esplorazione, rng)
        if par is not None:
            brevi.append(vai(par, c["brevi"], c["liscio"][0] if k % 2 else 0.0))
        if avanzamento:
            avanzamento(0.5 * (k + 1) / c["partenze"])
    tieni = int(c["tieni"])
    medie = [vai(x["par"], c["medie"], c["liscio"][1] if x["liscio"] else 0.0)
             for x in migliori(brevi, max(tieni, c["partenze"] // 8))]
    cima = migliori([vai(x["par"], c["lunghe"], 0.0) for x in migliori(medie, tieni)], tieni)
    for g in range(int(c["giri"])):
        figli = []
        for genitore in cima[: int(c["genitori"])]:
            x0 = lm.vettore(genitore["par"])
            for _ in range(int(c["figli"])):
                par = Parametri(rete.nodo, rete.Cn.cpu().numpy(), livelli, dict(G=1.0, spinta=1.0, scala_tempo=1.0, beta=0.3,
                                guadagno=1.0, fondo=1e-9), 4, 0, rete.device)
                for _ in range(20):
                    lm.scrivi(par, x0 + c["raggio"] * torch.as_tensor(rng.standard_normal(x0.numel()), device=x0.device))
                    rete.azzera()
                    if rete.stabile(par.fisici()):
                        figli.append(vai(par, c["medie"], 0.0))
                        break
        cima = migliori(cima + figli, tieni)
        if avanzamento:
            avanzamento(0.6 + 0.4 * (g + 1) / c["giri"])
    return migliori([vai(x["par"], c["lunghe"], 0.0) for x in cima[:3]] + cima[3:], tieni)
