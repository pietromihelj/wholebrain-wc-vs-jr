"""Connettoma: normalizzazione, scala (logaritmica o lineare) e le versioni alterate per le ablazioni."""
from __future__ import annotations

import numpy as np


def normalizza(C: np.ndarray) -> np.ndarray:
    """Divide per la forza media in ingresso: con G = 1 una regione media riceve 1."""
    C = np.asarray(C, float)
    if C.ndim != 2 or not np.allclose(C, C.T) or (C < 0).any():
        raise ValueError("C deve essere quadrata, simmetrica e non negativa")
    scala = C.sum(axis=1).mean()
    if scala <= 0:
        raise ValueError("connettoma vuoto")
    return C / scala


def lineare(C: np.ndarray) -> np.ndarray:
    """Disfa il logaritmo dei soli collegamenti esistenti (base naturale ASSUNTA: ENIGMA non la dichiara)."""
    return np.where(C > 0, np.exp(C), 0.0)


def rimescolato(C: np.ndarray, D: np.ndarray, seed: int = 69, fattore_scambi: float = 10.0) -> np.ndarray:
    """Scambi di archi che conservano il grado di ogni nodo; i pesi seguono il rango della distanza."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices_from(C, 1)
    m = C[iu] > 0
    a, b, w = iu[0][m], iu[1][m], C[iu][m]
    A = np.zeros(C.shape, bool)
    A[a, b] = A[b, a] = True
    ea, eb = a.copy(), b.copy()
    for _ in range(int(fattore_scambi * ea.size)):
        i, j = rng.integers(0, ea.size, 2)
        p, q, r, s = ea[i], eb[i], ea[j], eb[j]
        if rng.random() < 0.5:
            r, s = s, r
        if i == j or len({p, q, r, s}) < 4 or A[p, s] or A[r, q]:
            continue
        A[p, q] = A[q, p] = A[r, s] = A[s, r] = False
        A[p, s] = A[s, p] = A[r, q] = A[q, r] = True
        ea[i], eb[i], ea[j], eb[j] = p, s, r, q
    na, nb = np.where(np.triu(A, 1))
    nuovi = np.empty_like(w)
    nuovi[np.argsort(D[na, nb], kind="stable")] = w[np.argsort(D[a, b], kind="stable")]
    out = np.zeros_like(C, dtype=float)
    out[na, nb] = nuovi
    return out + out.T


def da_distanza(C: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Solo geometria: stesso numero di archi e stessi pesi, dati alle coppie piu' vicine."""
    iu = np.triu_indices_from(C, 1)
    w = np.sort(C[iu][C[iu] > 0])[::-1]
    ordine = np.argsort(D[iu], kind="stable")[:w.size]
    out = np.zeros_like(C, dtype=float)
    out[iu[0][ordine], iu[1][ordine]] = w
    return out + out.T


def prepara(C: np.ndarray, D: np.ndarray, scala: str = "log", struttura: str = "vero", seed: int = 69) -> np.ndarray:
    if scala not in ("log", "lineare") or struttura not in ("vero", "rimescolato", "distanza"):
        raise ValueError(f"connettoma non riconosciuto: {scala}, {struttura}")
    if struttura == "rimescolato":
        C = rimescolato(C, D, seed)
    elif struttura == "distanza":
        C = da_distanza(C, D)
    if scala == "lineare":
        C = lineare(C)
    return normalizza(C)
