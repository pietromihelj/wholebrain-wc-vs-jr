"""Distanze tra regioni (i ritardi sono distanza / velocita') e le versioni alterate per le ablazioni."""
from __future__ import annotations

import numpy as np


def distanze(punti: np.ndarray) -> np.ndarray:
    diff = punti[:, None, :] - punti[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def prepara(D: np.ndarray, tipo: str = "veri") -> np.ndarray:
    if tipo == "veri":
        return D
    if tipo == "nulli":
        return np.zeros_like(D)
    if tipo == "uguali":                                   # stesso ritardo medio, nessuna struttura
        out = np.full_like(D, D[np.triu_indices_from(D, 1)].mean())
        np.fill_diagonal(out, 0.0)
        return out
    raise ValueError(f"ritardi non riconosciuti: {tipo}")
