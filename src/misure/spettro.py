"""Spettri: stime dai dati, finestra da applicare al modello, pesi in frequenza. Usato da dati E modello."""
from __future__ import annotations

import numpy as np

FREQS = np.arange(2.0, 30.01, 1.0)
BANDE = {"delta": (2, 3), "theta": (4, 7), "alfa": (8, 13), "beta": (14, 30), "tutto": (2, 30)}


def cross_spettro_epoche(E: np.ndarray, fs: float):
    """Cross-spettro unilaterale (n_freq, n_ch, n_ch) da epoche (n_ep, n_ch, n_campioni), finestra di Hann."""
    E = np.asarray(E, float)
    n = E.shape[2]
    win = np.hanning(n)
    X = np.fft.rfft((E - E.mean(axis=2, keepdims=True)) * win, axis=2)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    scala = np.full(freqs.size, 2.0 / (fs * (win ** 2).sum()))
    scala[0] /= 2
    if n % 2 == 0:
        scala[-1] /= 2
    S = np.einsum("kcf,kdf->fcd", X, X.conj()) / E.shape[0]
    return freqs, S * scala[:, None, None]


def psd(x: np.ndarray, fs: float, nperseg: int):
    """PSD per canale (n_freq, n_ch) di un segnale continuo (n_ch, n_t), segmenti sovrapposti al 50%."""
    partenze = range(0, x.shape[1] - nperseg + 1, nperseg // 2)
    f, S = cross_spettro_epoche(np.stack([x[:, s:s + nperseg] for s in partenze]), fs)
    return f, np.real(np.einsum("fii->fi", S))


def coerenza(S: np.ndarray) -> np.ndarray:
    """Coerenza complessa C_ab = S_ab / sqrt(S_aa S_bb)."""
    d = np.sqrt(np.real(np.einsum("...ii->...i", S)))
    return S / (d[..., :, None] * d[..., None, :])


def pesi(freqs: np.ndarray) -> np.ndarray:
    """w ~ 1/f: ogni ottava pesa uguale (deciso 2026-12-26)."""
    w = 1.0 / np.asarray(freqs, float)
    return w / w.sum()


def nucleo_hann(df: np.ndarray, finestra_s: float) -> np.ndarray:
    """|trasformata della finestra di Hann|^2 allo scarto `df` (Hz): la sfocatura che la stima applica ai dati."""
    x = np.abs(np.asarray(df, float)) * finestra_s
    den = 1.0 - x ** 2
    vicino = np.abs(den) < 1e-6
    return np.where(vicino, 0.5, np.sinc(x) / np.where(vicino, 1.0, den)) ** 2


def maschera(freqs: np.ndarray, banda) -> np.ndarray:
    lo, hi = BANDE[banda] if isinstance(banda, str) else banda
    return (freqs >= lo) & (freqs <= hi)
