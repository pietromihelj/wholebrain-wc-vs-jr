"""Nodo di Jansen-Rit: TUTTE e sole le sue equazioni (potenziali in mV, tempo in s).

    y0'' = k^2 [A a S(y1 - y2)]                                                - 2 a k y0' - a^2 k^2 y0
    y1'' = k^2 [A a (p + sum_j WE_ij S(v_j) + C2 S(C1 y0))] + rumore           - 2 a k y1' - a^2 k^2 y1
    y2'' = k^2 [B b C4 S(C3 y0 + z)]                                           - 2 b k y2' - b^2 k^2 y2
    z''  = k^2 [A a sum_j WI_ij S(v_j)]                                        - 2 a k z'  - a^2 k^2 z
con v = y1 - y2 (ritardato nelle somme), WE = G (1 - beta) C, WI = G beta C. z e' la sinapsi eccitatoria con cui
il segnale delle altre aree entra negli inibitori. C1 = C, C2 = 0.8 C, C3 = C4 = 0.25 C.

Lettura EEG: "y1_y2" (standard) oppure "y1" (controllo).
"""
from __future__ import annotations

import numpy as np
import torch

NOME = "jr"
COSTANTI = dict(B_su_A=22.0 / 3.25, b_su_a=0.5, C=135.0)          # addestrabili
FISSE = dict(A=3.25, a=100.0, e0=2.5, v0=6.0, r=0.56)
LETTURE = ("y1_y2", "y1")


def S(v):
    return 2.0 * FISSE["e0"] * torch.sigmoid(FISSE["r"] * (v - FISSE["v0"]))


def dS(v):
    q = torch.sigmoid(FISSE["r"] * (v - FISSE["v0"]))
    return 2.0 * FISSE["e0"] * FISSE["r"] * q * (1.0 - q)


def _interni(v, ctx):
    A, a, C = FISSE["A"], FISSE["a"], ctx["C"]
    Sv = S(v)
    y0 = A / a * Sv
    u = 0.25 * C * y0 + A / a * (ctx["WI"] @ Sv)          # ingresso degli inibitori
    return A, a, C, Sv, y0, u


def punto_iniziale(n, device):
    return torch.zeros(n, dtype=torch.float64, device=device)


def residuo(v, ctx):
    A, a, C, Sv, y0, u = _interni(v, ctx)
    B, b = A * ctx["B_su_A"], a * ctx["b_su_a"]
    return v - A / a * (ctx["spinta"] + ctx["WE"] @ Sv + 0.8 * C * S(C * y0)) + B / b * 0.25 * C * S(u)


def jacobiana(v, ctx):
    A, a, C, Sv, y0, u = _interni(v, ctx)
    B, b = A * ctx["B_su_A"], a * ctx["b_su_a"]
    d = dS(v)
    dy0 = A / a * d
    diag = 1.0 - A / a * 0.8 * C * C * dS(C * y0) * dy0
    du = torch.diag(0.25 * C * dy0) + A / a * ctx["WI"] * d[None, :]
    return torch.diag(diag) - A / a * ctx["WE"] * d[None, :] + (B / b * 0.25 * C * dS(u))[:, None] * du


def lineare(v, ctx, s, K, k, sigma, lettura, smussamento_s=0.0):
    A, a, C, Sv, y0, u = _interni(v, ctx)
    B, b = A * ctx["B_su_A"], a * ctx["b_su_a"]
    he = A * a / (s + a) ** 2
    hi = B * b / (s + b) ** 2
    d = dS(v)
    alfa = he * d
    gam = he * 0.8 * C * C * dS(C * y0)
    g = hi * 0.25 * C * dS(u)                                 # quanto gli inibitori riportano indietro
    h = he / (1.0 - alfa * (gam - g * 0.25 * C))
    Weff = K * ctx["WE"] - g[:, :, None] * (K * ctx["WI"])
    P = h[:, :, None] * Weff * d[None, None, :]
    rumore = h * sigma / k
    R = None
    if lettura == "y1":                                       # y1 = v + y2
        uno = torch.eye(v.numel(), dtype=torch.complex128, device=v.device)
        R = uno + torch.diag_embed(g * 0.25 * C * alfa) + (g * he)[:, :, None] * (K * ctx["WI"]) * d[None, None, :]
    return P, rumore, R


def blocchi_locali(v, ctx):
    """(n, 6, 6): stati y0, y1, y2 e derivate di ogni regione isolata."""
    A, a, C, Sv, y0, u = _interni(v, ctx)
    B, b = A * ctx["B_su_A"], a * ctx["b_su_a"]
    n = v.numel()
    J = torch.zeros((n, 6, 6), dtype=torch.float64, device=v.device)
    J[:, 0, 3] = J[:, 1, 4] = J[:, 2, 5] = 1.0
    J[:, 3, 0] = J[:, 4, 1] = -a * a
    J[:, 3, 3] = J[:, 4, 4] = -2 * a
    J[:, 5, 2] = -b * b
    J[:, 5, 5] = -2 * b
    d = dS(v)
    J[:, 3, 1] = A * a * d
    J[:, 3, 2] = -A * a * d
    J[:, 4, 0] = A * a * 0.8 * C * C * dS(C * y0)
    J[:, 5, 0] = B * b * (0.25 * C) ** 2 * dS(u)
    return J


# ---------------------------------------------------------------- simulazione (numpy)
N_STATI = 8                    # y0, y1, y2, y0', y1', y2', z, z'   (le derivate divise per k)
STATO_RUMORE = 4


def _Sn(v):
    with np.errstate(over="ignore"):
        return 2.0 * FISSE["e0"] / (1.0 + np.exp(FISSE["r"] * (FISSE["v0"] - v)))


def uscita(y, c):
    """Cio' che la regione manda alle altre: la frequenza di scarica dei piramidali."""
    return _Sn(y[:, 1] - y[:, 2])


def stato_iniziale(v, ctx):
    A, a, C, Sv, y0, u = _interni(v, ctx)
    B, b = A * ctx["B_su_A"], a * ctx["b_su_a"]
    y = torch.zeros((v.numel(), N_STATI), dtype=torch.float64, device=v.device)
    y[:, 0] = y0
    y[:, 2] = B / b * 0.25 * C * S(u)
    y[:, 1] = v + y[:, 2]
    y[:, 6] = u - 0.25 * C * y0
    return y.cpu().numpy()


def deriva(y, inp_e, inp_i, k, c):
    A, a, C = FISSE["A"], FISSE["a"], c["C"]
    B, b = A * c["B_su_A"], a * c["b_su_a"]
    y0, y1, y2, y3, y4, y5, z, z1 = (y[:, i] for i in range(N_STATI))
    d3 = A * a * _Sn(y1 - y2) - 2 * a * y3 - a * a * y0
    d4 = A * a * (c["spinta"] + inp_e + 0.8 * C * _Sn(C * y0)) - 2 * a * y4 - a * a * y1
    d5 = B * b * 0.25 * C * _Sn(0.25 * C * y0 + z) - 2 * b * y5 - b * b * y2
    d7 = A * a * inp_i - 2 * a * z1 - a * a * z
    return k[:, None] * np.stack([y3, y4, y5, d3, d4, d5, z1, d7], axis=1)


def rumore_simulazione(sigma, c):
    return FISSE["A"] * FISSE["a"] * sigma


def leggi(y, inp_e, c, lettura):
    return y[:, 1].copy() if lettura == "y1" else y[:, 1] - y[:, 2]
