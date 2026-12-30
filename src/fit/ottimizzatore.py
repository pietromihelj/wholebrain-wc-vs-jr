"""Discesa del gradiente (Adam) con controllo di stabilita': se la rete diventa instabile si torna indietro e si
riduce il passo. Per beta "tipi": la temperatura scende durante il fit, poi le appartenenze si fissano."""
from __future__ import annotations

import warnings

import numpy as np
import torch

from ..modello import stabilita
from . import limiti as lim
from .errore import errori, fondo_massimo


def temperatura(passo: int, passi: int, cfg: dict) -> float:
    quota = min(1.0, passo / max(1.0, cfg["frazione"] * passi))
    return float(cfg["iniziale"] * (cfg["finale"] / cfg["iniziale"]) ** quota)


def peso_sincronia(passo: int, passi: int, cfg: dict) -> float:
    """Fit a tappe: la sincronia parte da `inizio` volte il suo peso e sale fino al peso pieno."""
    t = cfg.get("tappe") or {}
    if t.get("frazione", 0.0) <= 0:
        return float(cfg["peso_sincronia"])
    quota = min(1.0, passo / (t["frazione"] * passi))
    return float(cfg["peso_sincronia"] * (t.get("inizio", 0.0) + (1.0 - t.get("inizio", 0.0)) * quota))


def fit(rete, par, bersaglio, cfg: dict, limiti: dict, avanzamento=None) -> dict:
    """`cfg`: passi, lr, peso_spettro, peso_sincronia, peso_regioni, peso_limiti, controllo_ogni, temperatura;
    facoltativi: margine {peso, soglia, smorzamento}, tappe {frazione, inizio}."""
    passi, lr, ogni = int(cfg["passi"]), float(cfg["lr"]), int(cfg.get("controllo_ogni", 10))
    cfg_t = cfg.get("temperatura", dict(iniziale=1.0, finale=0.05, frazione=0.7))
    tipi = par.livelli["beta"] == "tipi"
    T = lambda i: temperatura(i, passi, cfg_t) if tipi else 1.0
    passo_duro = int(cfg_t["frazione"] * passi) if tipi else passi + 1
    margine = cfg.get("margine") or {}
    opt = torch.optim.Adam(par.tensori(), lr=lr)

    def stabile(i):
        return rete.stabile(par.fisici(T(i)))

    def copia():
        return [p.detach().clone() for p in par.tensori()], None if rete.v is None else rete.v.clone()

    def ripristina(c):
        with torch.no_grad():
            for p, q in zip(par.tensori(), c[0]):
                p.copy_(q)
        rete.v = None if c[1] is None else c[1].clone()

    rete.azzera()
    if not stabile(0):
        raise RuntimeError("il punto di partenza e' instabile")
    buono = ultimo = copia()
    storia, ritorni, it, giri, info = [], 0, 0, 0, {}
    motivi: dict = {}
    while it < passi and giri < 2 * passi:
        giri += 1
        if tipi and it >= passo_duro and not par.duro:
            prima = storia[-1][0] if storia else float("nan")
            nettezza = par.nettezza(T(it))
            par.indurisci()
            if stabile(it):
                info = dict(passo_fissaggio=it, errore_prima=prima, nettezza={k: v.tolist() for k, v in nettezza.items()})
                buono = ultimo = copia()
                opt = torch.optim.Adam(par.tensori(), lr=lr)
            else:
                par.duro = False
                passo_duro = passi + 1
                warnings.warn("fissare i tipi rende la rete instabile: restano sfumati")
                info = dict(fissaggio="non riuscito")
        prima_del_passo = copia()
        fallito = None
        try:
            f = par.fisici(T(it))
            lp, ecc = rete.osserva(rete.spettro_sensori(f), par.p["log_guadagno2"], par.p["log_fondo"], bersaglio.n_epoche)
            s, y = errori(lp, ecc, bersaglio)
            s_n, y_n = s / bersaglio.tetto_spettro, y / bersaglio.tetto_sincronia
            perdita = (cfg["peso_spettro"] * s_n + peso_sincronia(it, passi, cfg) * y_n
                       + cfg["peso_regioni"] * par.penalita_regioni() + cfg["peso_limiti"] * lim.penalita(f, limiti))
            if margine.get("peso", 0.0) > 0:
                perdita = perdita + margine["peso"] * stabilita.penalita_margine(*rete.anello, margine["soglia"], margine["smorzamento"])
            opt.zero_grad()
            perdita.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in par.tensori()):
                raise RuntimeError("gradiente non finito")
            torch.nn.utils.clip_grad_norm_(par.tensori(), 10.0)
            ultimo = prima_del_passo
            opt.step()
            with torch.no_grad():
                par.p["log_fondo"].clamp_(max=fondo_massimo(bersaglio))
        except RuntimeError as e:
            fallito, indietro = str(e), ultimo
        if fallito is None and (it + 1) % ogni == 0 and not stabile(it):
            fallito, indietro = "instabile", buono
        if fallito is not None:
            ripristina(indietro)
            ultimo = buono
            ritorni += 1
            motivi[fallito] = motivi.get(fallito, 0) + 1
            for g in opt.param_groups:
                g["lr"] *= 0.6
            opt.state.clear()
            if ritorni > 40:
                warnings.warn(f"fit fermato al passo {it}: troppi ritorni indietro ({fallito})")
                break
            continue
        it += 1
        storia.append((float(perdita.detach()), float(s_n.detach()), float(y_n.detach())))
        for g in opt.param_groups:
            g["lr"] = min(lr, g["lr"] * 1.02)
        if it % ogni == 0:
            buono = copia()
        if avanzamento:
            avanzamento(it / passi, storia[-1][0])
    if not stabile(it):
        ripristina(buono)
    return dict(storia=np.array(storia).reshape(-1, 3), ritorni=ritorni, passi_fatti=it, temperatura=T(it), tipi=info, motivi=motivi)
