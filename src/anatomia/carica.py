"""Anatomia vera (da data/external) o finta (per provare il codice senza dati)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ritardi import distanze


@dataclass(frozen=True)
class Anatomia:
    C: np.ndarray          # (n, n) connettoma non normalizzato
    D: np.ndarray          # (n, n) distanze in mm
    L: np.ndarray          # (n_canali, n) leadfield, average reference
    centroidi: np.ndarray  # (n, 3) mm
    regioni: list
    canali: list
    finta: bool = True

    @property
    def n(self) -> int:
        return self.C.shape[0]


def finta(n: int = 8, n_canali: int = 6, seed: int = 69, densita: float = 0.4) -> Anatomia:
    """Punti su due calotte, connettoma sparso che decade con la distanza, dipoli radiali. Nessuna conclusione
    scientifica puo' venire da qui."""
    rng = np.random.default_rng(seed)
    pts = []
    for segno in (-1, 1):
        v = rng.normal(size=(n // 2, 3))
        v[:, 0] = np.abs(v[:, 0]) * segno + 0.15 * segno
        pts.append(70.0 * v / np.linalg.norm(v, axis=1, keepdims=True))
    cen = np.vstack(pts)
    n = len(cen)
    D = distanze(cen)
    prob = np.exp(-D / 60.0)
    iu = np.triu_indices(n, 1)
    mask = np.triu(rng.random((n, n)) < densita * prob / prob[iu].mean(), 1)
    C = np.triu((1.2 + 11.4 * rng.random((n, n)) * np.exp(-D / 150.0)) * mask, 1)
    for i in range(n - 1):                                  # catena debole: grafo connesso
        C[i, i + 1] = max(C[i, i + 1], 1.5)
    C = C + C.T
    el = rng.normal(size=(n_canali, 3))
    el = 100.0 * el / np.linalg.norm(el, axis=1, keepdims=True)
    r = el[:, None, :] - cen[None]
    L = (r * (cen / 70.0)[None]).sum(-1) / np.linalg.norm(r, axis=2) ** 3
    L = L - L.mean(axis=0, keepdims=True)
    return Anatomia(C, D, L / np.abs(L).max(), cen, [f"reg{i}" for i in range(n)], [f"Ch{i}" for i in range(n_canali)])


def vera(radice: str | Path = "data/external") -> Anatomia:
    radice = Path(radice)
    e, a = radice / "enigma", radice / "anatomy"
    righe = lambda p: [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
    return Anatomia(np.load(e / "sc_ctx.npy"), np.load(a / "distances_mm.npy"), np.load(a / "leadfield_dk68.npy"),
                    np.load(a / "centroids_mm.npy"), righe(e / "sc_ctx_labels.txt"), righe(a / "channel_names.txt"),
                    finta=False)
