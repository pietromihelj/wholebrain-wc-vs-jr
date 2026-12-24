"""MODELLO DI OSSERVAZIONE EEG (brief, sez. 6): leadfield + guadagno globale + fondo + riferimento.

Categoria: SOLO osservazione. Non contiene dinamica ne' anatomia (arrivano come input).

  EEG_e(t) = g * sum_i L_ei x_i(t) + eps_e(t)

- L: leadfield (n_canali, n_regioni) con average reference (gia' applicata in anatomy.region_leadfield).
- g: UN solo guadagno globale (uno per canale cancellerebbe la topografia).
- eps: fondo di osservazione, bianco e indipendente tra canali, densita' `floor` (unita'^2/Hz, unilaterale).
  Dopo l'average reference il fondo diventa correlato tra canali: S_eps = floor * (I - 11^T/n_ch).
- In regime lineare sigma (rumore dinamico) = 1: g e sigma sono ridondanti (brief 6), g^2 assorbe la scala.

Cross-spettro ai sensori:  S_eeg(f) = g^2 L S_x(f) L^T + floor * P_avg,   P_avg = I - 11^T/n_ch
Nel log-spettro, g e floor sono ottimizzabili con un "ciclo interno" (`fit_gain_floor`).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def average_reference_matrix(n_ch: int) -> np.ndarray:
    return np.eye(n_ch) - np.ones((n_ch, n_ch)) / n_ch


def sensor_cross_spectrum(S_x: np.ndarray, L: np.ndarray, gain: float = 1.0, floor: float = 0.0) -> np.ndarray:
    """S_eeg (nf, n_ch, n_ch) da S_x (nf, n, n): g^2 L S_x L^T + floor * P_avg."""
    S = gain ** 2 * np.einsum("ce,fed,kd->fck", L, S_x, L.conj())
    if floor:
        S = S + floor * average_reference_matrix(L.shape[0])[None]
    return S


def sensor_psd(S_x: np.ndarray, L: np.ndarray, gain: float = 1.0, floor: float = 0.0) -> np.ndarray:
    """Solo la diagonale (PSD per canale), (nf, n_ch), reale: evita di formare l'intera matrice."""
    p = gain ** 2 * np.real(np.einsum("ce,fed,cd->fc", L, S_x, L.conj()))
    if floor:
        p = p + floor * (1.0 - 1.0 / L.shape[0])        # diag(P_avg)
    return p


def component_psd(S_x: np.ndarray, L: np.ndarray) -> np.ndarray:
    """PSD per canale con g=1 e floor=0 (la parte 'dinamica pura'): input del ciclo interno."""
    return sensor_psd(S_x, L, 1.0, 0.0)


def fit_gain_floor(psd_dyn: np.ndarray, target_log: np.ndarray, weights: np.ndarray,
                   n_ch: int, with_floor: bool = True) -> dict:
    """Ciclo interno: trova g^2 e floor che minimizzano l'errore pesato sul log-spettro
        loss = sum_{f,c} w_f (log(g^2 psd_dyn[f,c] + floor*(1-1/n_ch)) - target_log[f,c])^2 / sum(w) / n_ch
    psd_dyn, target_log: (nf, n_ch) (target_log = log PSD dei dati). weights: (nf,) pesi in frequenza.

    Senza floor, il guadagno e' analitico: log g^2 = media pesata di (target_log - log psd_dyn).
    Con floor: minimi quadrati non lineari in (log g^2, log floor), con avvio dalla soluzione senza floor
    (il floor parte piccolo). Ritorna dict(gain, floor, loss, floor_share) dove floor_share = frazione media
    (pesata) della potenza spiegata dal fondo: se vicina a 1 il fondo assorbe quasi tutto (brief, rischi)."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    lp = np.log(psd_dyn)
    resid0 = target_log - lp
    lg2 = float((w[:, None] * resid0).sum() / n_ch)                   # soluzione analitica senza floor
    base_loss = float((w[:, None] * (resid0 - lg2) ** 2).sum() / n_ch)
    if not with_floor:
        return dict(gain=float(np.exp(0.5 * lg2)), floor=0.0, loss=base_loss, floor_share=0.0)
    dc = 1.0 - 1.0 / n_ch
    sw = np.sqrt(w)[:, None] / np.sqrt(n_ch)

    def res(p):
        lg, lfl = np.clip(p, -60.0, 60.0)               # evita overflow di exp durante la ricerca
        model = np.log(np.exp(lg) * psd_dyn + np.exp(lfl) * dc)
        return (sw * (model - target_log)).ravel()

    p0 = [lg2, lg2 + float(np.log(psd_dyn.min())) - 6.0]              # floor iniziale molto sotto il minimo
    sol = least_squares(res, p0, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=300)
    lg, lfl = sol.x
    loss = float((sol.fun ** 2).sum())
    if loss > base_loss:                                              # il floor non migliora: tienilo a ~0
        return dict(gain=float(np.exp(0.5 * lg2)), floor=0.0, loss=base_loss, floor_share=0.0)
    dyn, fl = np.exp(lg) * psd_dyn, np.exp(lfl) * dc
    share = float((w[:, None] * (fl / (dyn + fl))).sum() / n_ch)
    return dict(gain=float(np.exp(0.5 * lg)), floor=float(np.exp(lfl)), loss=loss, floor_share=share)
