"""Nodo di Wilson-Cowan: TUTTE e sole le sue equazioni.

    tau_E/k dE_i/dt = -E_i + S_E( c_ee E_i - c_ei I_i + P_i + sum_j WE_ij E_j(t - ritardo) ) + rumore
    tau_I/k dI_i/dt = -I_i + S_I( c_ie E_i - c_ii I_i       + sum_j WI_ij E_j(t - ritardo) )
con WE = G (1 - beta) C (arriva agli eccitatori) e WI = G beta C (arriva agli inibitori).

Lettura EEG: "ingresso_netto" (corrente che arriva agli eccitatori) oppure "E" (attivita', controllo).
`ctx`: dict con WE, WI (n, n), spinta (n,), e le costanti (n,).
"""
from __future__ import annotations

import numpy as np
import torch

NOME = "wc"
COSTANTI = dict(c_ee=12.0, c_ei=12.0, c_ie=15.0, c_ii=3.0, tau_ratio=1.0)    # addestrabili (tau_ratio = tau_I/tau_E)
FISSE = dict(a_e=1.3, th_e=4.0, a_i=2.0, th_i=3.7, tau_e=0.010)
LETTURE = ("ingresso_netto", "E")


def _sig(x, a, th, xp=torch):
    base = 1.0 / (1.0 + np.exp(a * th))
    return 1.0 / (1.0 + xp.exp(-a * (x - th))) - base


def _pendenza(x, a, th):
    q = torch.sigmoid(a * (x - th))
    return a * q * (1.0 - q)


def _ingressi(v, ctx):
    n = ctx["spinta"].numel()
    E, I = v[:n], v[n:]
    xe = ctx["c_ee"] * E - ctx["c_ei"] * I + ctx["spinta"] + ctx["WE"] @ E
    xi = ctx["c_ie"] * E - ctx["c_ii"] * I + ctx["WI"] @ E
    return E, I, xe, xi


def punto_iniziale(n, device):
    return torch.zeros(2 * n, dtype=torch.float64, device=device)


def residuo(v, ctx):
    E, I, xe, xi = _ingressi(v, ctx)
    return torch.cat([E - _sig(xe, FISSE["a_e"], FISSE["th_e"]), I - _sig(xi, FISSE["a_i"], FISSE["th_i"])])


def jacobiana(v, ctx):
    _, _, xe, xi = _ingressi(v, ctx)
    fe, fi = _pendenza(xe, FISSE["a_e"], FISSE["th_e"]), _pendenza(xi, FISSE["a_i"], FISSE["th_i"])
    uno = torch.eye(fe.numel(), dtype=torch.float64, device=fe.device)
    su = torch.cat([uno - torch.diag(fe * ctx["c_ee"]) - fe[:, None] * ctx["WE"], torch.diag(fe * ctx["c_ei"])], dim=1)
    giu = torch.cat([-torch.diag(fi * ctx["c_ie"]) - fi[:, None] * ctx["WI"], uno + torch.diag(fi * ctx["c_ii"])], dim=1)
    return torch.cat([su, giu], dim=0)


def lineare(v, ctx, s, K, k, sigma, lettura, smussamento_s=0.0):
    """Sistema linearizzato in frequenza. s = i w / k (nf, n); K (nf, n, n) = ritardi exp(-i w tau).
    Ritorna (anello P, rumore, R): attivita' V = (I - P)^-1 diag(rumore), lettura = R V (R None = V)."""
    _, _, xe, xi = _ingressi(v, ctx)
    fe, fi = _pendenza(xe, FISSE["a_e"], FISSE["th_e"]), _pendenza(xi, FISSE["a_i"], FISSE["th_i"])
    tau_e = FISSE["tau_e"]
    Q = tau_e * ctx["tau_ratio"] * s + 1.0 + fi * ctx["c_ii"]
    q = ctx["c_ei"] * fi / Q                                  # quanto gli inibitori riportano indietro
    D = tau_e * s + 1.0 - fe * ctx["c_ee"] + fe * q * ctx["c_ie"]
    Weff = K * ctx["WE"] - q[:, :, None] * (K * ctx["WI"])
    P = (fe / D)[:, :, None] * Weff
    rumore = tau_e * sigma / (k * D)
    if lettura == "E":
        R = None
    else:
        R = torch.diag_embed(ctx["c_ee"] - q * ctx["c_ie"]) + Weff
        if smussamento_s > 0:
            R = R / (smussamento_s * s + 1.0)[:, :, None]
    return P, rumore, R


def blocchi_locali(v, ctx):
    """Jacobiana di ogni regione isolata (n, 2, 2), a ingresso di rete fisso."""
    _, _, xe, xi = _ingressi(v, ctx)
    fe, fi = _pendenza(xe, FISSE["a_e"], FISSE["th_e"]), _pendenza(xi, FISSE["a_i"], FISSE["th_i"])
    te = FISSE["tau_e"]
    ti = te * ctx["tau_ratio"]
    J = torch.stack([torch.stack([(-1 + fe * ctx["c_ee"]) / te, -fe * ctx["c_ei"] / te], dim=-1),
                     torch.stack([fi * ctx["c_ie"] / ti, (-1 - fi * ctx["c_ii"]) / ti], dim=-1)], dim=-2)
    return J


# ---------------------------------------------------------------- simulazione (numpy)
N_STATI = 2
STATO_RUMORE = 0


def uscita(y, c):
    """Cio' che la regione manda alle altre: l'attivita' eccitatoria."""
    return y[:, 0]


def stato_iniziale(v, ctx):
    return v.reshape(2, -1).T.cpu().numpy().copy()


def deriva(y, inp_e, inp_i, k, c):
    E, I = y[:, 0], y[:, 1]
    dE = k / FISSE["tau_e"] * (-E + _sig(c["c_ee"] * E - c["c_ei"] * I + c["spinta"] + inp_e, FISSE["a_e"], FISSE["th_e"], np))
    dI = k / (FISSE["tau_e"] * c["tau_ratio"]) * (-I + _sig(c["c_ie"] * E - c["c_ii"] * I + inp_i, FISSE["a_i"], FISSE["th_i"], np))
    return np.stack([dE, dI], axis=1)


def rumore_simulazione(sigma, c):
    return sigma


def leggi(y, inp_e, c, lettura):
    if lettura == "E":
        return y[:, 0].copy()
    return c["c_ee"] * y[:, 0] - c["c_ei"] * y[:, 1] + c["spinta"] + inp_e
