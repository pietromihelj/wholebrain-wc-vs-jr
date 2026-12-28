"""Connettivita' tra canali: predetta dal modello e misurata nei dati (validazione NON fittata, brief sez. 7).

Metrica primaria (PROPOSTA, da dichiarare prima di guardare i dati): modulo della coerenza immaginaria,
    |Im S_ij(f)| / sqrt(S_ii(f) S_jj(f)),  mediato nella banda (default alfa 8-13 Hz),
una matrice (n_canali x n_canali). Perche' la parte immaginaria: la conduzione di volume (un sorgente che arriva
a due elettrodi con lo stesso ritardo) produce cross-spettro REALE; solo un ritardo vero tra le sorgenti da' una
parte immaginaria. Costo: si perde anche la sincronia vera a ritardo zero.

Lato modello e' ANALITICA: il cross-spettro ai sensori e' g^2 L S_x L^T + fondo (observation.py). Il fondo e il
guadagno restano quelli del fit dello spettro (brief: "tenerlo fisso dal fit spettrale alla validazione").
Caso limite noto: con G = 0 il cross-spettro e' reale (regioni indipendenti, mescolate dal leadfield) quindi la
connettivita' immaginaria e' ZERO per costruzione: non e' una prova contro G=0 (brief sez. 8).

Il confronto dati-modello e' sulla TOPOGRAFIA della connettivita': correlazione (Pearson e Spearman) tra i
valori delle coppie di canali (triangolo superiore). Non si confronta il livello assoluto: dipende dal fondo.
Prima di usarla come validazione va misurata la riproducibilita' split-half nei dati (`split_half_reproducibility`).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr

from . import features, observation
from .linear_spectra import regional_cross_spectrum

ALPHA = (8.0, 13.0)


def imag_coherence_band(S: np.ndarray, freqs: np.ndarray, band=ALPHA) -> np.ndarray:
    """(n_ch, n_ch): media in banda di |coerenza immaginaria|; diagonale 0."""
    m = features.band_mask(freqs, band)
    if not m.any():
        raise ValueError(f"nessun bin di frequenza in {band}")
    ic = features.abs_imag_coherence(S[m]).mean(axis=0)
    np.fill_diagonal(ic, 0.0)
    return ic


def model_sensor_cross_spectrum(net, L: np.ndarray, freqs: np.ndarray, gain: float, floor: float) -> np.ndarray:
    """Cross-spettro modello ai sensori (n_f, n_ch, n_ch) per una rete gia' costruita."""
    return observation.sensor_cross_spectrum(regional_cross_spectrum(net, freqs), L, gain, floor)


def model_connectivity(net, L, gain: float, floor: float, band=ALPHA, df: float = 0.5,
                       window_s: float | None = None) -> np.ndarray:
    """Connettivita' immaginaria predetta (n_ch, n_ch). Usa una griglia fine nella banda (df Hz)."""
    freqs = np.arange(band[0], band[1] + 1e-9, df)
    def sensor(f):
        return model_sensor_cross_spectrum(net, L, f, gain, floor)

    S = sensor(freqs) if window_s is None else features.windowed_spectrum(sensor, freqs, window_s)
    return imag_coherence_band(S, freqs, band)


def model_connectivity_by_freq(net, L, gain: float, floor: float, freqs, window_s: float | None = None) -> np.ndarray:
    """|coerenza immaginaria| predetta a ogni frequenza della griglia (n_f, n_ch, n_ch), diagonale 0."""
    def sensor(f):
        return model_sensor_cross_spectrum(net, L, f, gain, floor)

    freqs = np.asarray(freqs, float)
    S = sensor(freqs) if window_s is None else features.windowed_spectrum(sensor, freqs, window_s)
    ic = features.abs_imag_coherence(S)
    ic[:, np.arange(ic.shape[1]), np.arange(ic.shape[1])] = 0.0
    return ic


def similarity_by_freq(A: np.ndarray, B: np.ndarray) -> list[float]:
    """Correlazione (Pearson) delle topografie, una per frequenza; nan se una delle due e' costante."""
    return [topography_similarity(a, b)["pearson"] if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan")
            for a, b in zip(A, B)]


def data_connectivity(E: np.ndarray, fs: float, band=ALPHA) -> np.ndarray:
    """Connettivita' immaginaria dai dati: epoche (n_ep, n_ch, n_samp) di UN soggetto (o di un gruppo concatenato)."""
    f, S = features.epochs_cross_spectrum(E, fs)
    return imag_coherence_band(S, f, band)


def upper(M: np.ndarray) -> np.ndarray:
    return M[np.triu_indices_from(M, 1)]


def topography_similarity(A: np.ndarray, B: np.ndarray) -> dict:
    """Pearson e Spearman tra i valori delle coppie di due matrici di connettivita'."""
    a, b = upper(A), upper(B)
    return dict(pearson=float(pearsonr(a, b)[0]), spearman=float(spearmanr(a, b)[0]))


def group_connectivity(per_subject: np.ndarray) -> np.ndarray:
    """Media di gruppo di matrici (n_soggetti, n_ch, n_ch)."""
    return np.asarray(per_subject).mean(axis=0)


def split_half_reproducibility(per_subject: np.ndarray, n_rep: int = 50, seed: int = 69) -> dict:
    """Riproducibilita' split-half della topografia di gruppo: correlazione tra la media di meta' A e quella di meta' B,
    su n_rep divisioni casuali. Se e' bassa la connettivita' non puo' validare nulla (brief sez. 7): e' il TETTO
    della correlazione che qualsiasi modello puo' raggiungere con la media di gruppo."""
    rng = np.random.default_rng(seed)
    n = per_subject.shape[0]
    r = []
    for _ in range(n_rep):
        p = rng.permutation(n)
        A, B = per_subject[p[: n // 2]].mean(0), per_subject[p[n // 2: 2 * (n // 2)]].mean(0)
        r.append(topography_similarity(A, B)["pearson"])
    r = np.array(r)
    return dict(mean=float(r.mean()), sd=float(r.std()), values=r)
