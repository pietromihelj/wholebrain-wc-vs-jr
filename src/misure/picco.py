"""Picco dello spettro SOPRA il fondo che scende con la frequenza (retta in scala log-log)."""
from __future__ import annotations

import numpy as np

SOGLIA = 0.2      # quanto il picco deve sporgere (logaritmo naturale della potenza). PROPOSTA


def picchi(freqs: np.ndarray, log_psd: np.ndarray, soglia: float = SOGLIA) -> np.ndarray:
    """Frequenza del picco per ogni canale di `log_psd` (F, C); NaN se nessun picco sporge dal fondo.
    Il fondo si stima due volte: la seconda senza i punti che sporgono, per non farlo alzare dal picco."""
    x = np.log(np.asarray(freqs, float))
    out = np.full(log_psd.shape[1], np.nan)
    for c in range(log_psd.shape[1]):
        y = log_psd[:, c]
        usa = np.ones(y.size, bool)
        for _ in range(2):
            m, q = np.polyfit(x[usa], y[usa], 1)
            r = y - (m * x + q)
            usa = r <= np.percentile(r, 70)
        massimi = [i for i in range(1, y.size - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1] and r[i] > soglia]
        if massimi:
            out[c] = freqs[max(massimi, key=lambda i: r[i])]
    return out


def picco_globale(freqs: np.ndarray, log_psd: np.ndarray, soglia: float = SOGLIA) -> float:
    medio = np.log(np.exp(log_psd).mean(axis=1, keepdims=True))
    return float(picchi(freqs, medio, soglia)[0])


def concordanza(freqs, log_modello, log_dati, tolleranza_hz: float = 1.0) -> float:
    """Quota dei canali CON picco nei dati in cui il modello ha il picco entro la tolleranza."""
    d, m = picchi(freqs, log_dati), picchi(freqs, log_modello)
    ha = np.isfinite(d)
    if not ha.any():
        return float("nan")
    return float(np.mean(np.isfinite(m[ha]) & (np.abs(m[ha] - d[ha]) <= tolleranza_hz)))
