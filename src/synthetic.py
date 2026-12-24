"""Anatomia SINTETICA per testare il codice senza dati (nessun MNE, nessun download).

Serve SOLO a far girare e verificare la pipeline (rete, spettri, fit, null). Non e' un modello realistico
del cervello: nessuna conclusione scientifica puo' venire da qui. Le proprieta' imitano a grandi linee
l'anatomia vera (connettoma simmetrico sparso con pesi che decadono con la distanza, leadfield con
average reference), cosi' i test girano in condizioni simili a quelle reali.

Se esistono i file veri in `data/external/` si possono caricare con `load_real_anatomy` (vedi sotto).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .anatomy import pairwise_distances


@dataclass(frozen=True)
class Anatomy:
    """Pacchetto dei vincoli ANATOMICI (brief, sez. 4). Nessun parametro di dinamica o di osservazione."""
    C: np.ndarray          # (n, n) connettoma simmetrico non negativo, NON ancora normalizzato
    D: np.ndarray          # (n, n) distanze tra regioni, mm
    L: np.ndarray          # (n_canali, n) leadfield con average reference
    centroids: np.ndarray  # (n, 3) mm
    region_names: list
    channel_names: list
    h: np.ndarray | None = None   # gradiente (n,), non standardizzato; None se non disponibile
    synthetic: bool = True

    @property
    def n(self) -> int:
        return self.C.shape[0]


def synthetic_anatomy(n: int = 12, n_channels: int = 8, seed: int = 69, density: float = 0.35,
                      with_gradient: bool = True) -> Anatomy:
    """Anatomia finta: punti su una sfera (due emisferi), connettoma sparso che decade con la distanza,
    leadfield da dipoli radiali con decadimento 1/r^2 verso elettrodi sulla sfera esterna, average reference."""
    rng = np.random.default_rng(seed)
    n_half = n // 2
    # regioni: n/2 punti per emisfero, su una calotta di raggio 70 mm (x>0 destro, x<0 sinistro)
    pts = []
    for sign in (-1, +1):
        v = rng.normal(size=(n_half, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v[:, 0] = np.abs(v[:, 0]) * sign + sign * 0.15      # separa gli emisferi
        v *= 70.0 / np.linalg.norm(v, axis=1, keepdims=True)
        pts.append(v)
    centroids = np.vstack(pts)
    D = pairwise_distances(centroids)
    # connettoma: probabilita' di arco che decade con la distanza, pesi tipo "log" (1,2-12,6) come ENIGMA
    prob = np.exp(-D / 60.0)
    mask = np.triu(rng.random((n, n)) < density * prob / prob[np.triu_indices(n, 1)].mean(), 1)
    w = 1.2 + 11.4 * rng.random((n, n)) * np.exp(-D / 150.0)
    C = np.triu(w * mask, 1)
    C = C + C.T
    # garantisce un grafo connesso: aggiunge un anello debole
    for i in range(n):
        j = (i + 1) % n
        if C[i, j] == 0:
            C[i, j] = C[j, i] = 1.5
    # leadfield: elettrodi sulla sfera di raggio 100 mm; dipolo radiale in ogni regione
    elec = rng.normal(size=(n_channels, 3))
    elec = 100.0 * elec / np.linalg.norm(elec, axis=1, keepdims=True)
    L = np.zeros((n_channels, n))
    for j in range(n):
        u = centroids[j] / np.linalg.norm(centroids[j])
        r = elec - centroids[j]
        dist = np.linalg.norm(r, axis=1)
        L[:, j] = (r @ u) / dist ** 3
    L = L - L.mean(axis=0, keepdims=True)           # average reference
    L = L / np.abs(L).max()
    h = None
    if with_gradient:
        h = centroids[:, 1] + 10.0 * rng.normal(size=n)   # finto asse posteriore-anteriore + rumore
    return Anatomy(C=C, D=D, L=L, centroids=centroids,
                   region_names=[f"{'L' if i < n_half else 'R'}_reg{i % n_half}" for i in range(n)],
                   channel_names=[f"Ch{i}" for i in range(n_channels)], h=h, synthetic=True)


def load_real_anatomy(root: str | Path = "data/external") -> Anatomy:
    """Carica l'anatomia vera da `data/external/` (prodotta da `scripts/00_build_anatomy.py` e dall'export ENIGMA).
    Solleva FileNotFoundError se i file mancano (non versionati: vanno rigenerati su una macchina con i dati)."""
    root = Path(root)
    enigma, anat = root / "enigma", root / "anatomy"
    C = np.load(enigma / "sc_ctx.npy")
    names = [l.strip() for l in open(enigma / "sc_ctx_labels.txt", encoding="utf-8") if l.strip()]
    D = np.load(anat / "distances_mm.npy")
    L = np.load(anat / "leadfield_dk68.npy")
    cen = np.load(anat / "centroids_mm.npy")
    chans = [l.strip() for l in open(anat / "channel_names.txt", encoding="utf-8") if l.strip()]
    h = None
    gpath = enigma / "gradient_fc1_dk68.csv"
    if gpath.exists():
        import pandas as pd
        df = pd.read_csv(gpath)
        h = df.iloc[:, -1].to_numpy(float) if len(df) == len(names) else None
    return Anatomy(C=C, D=D, L=L, centroids=cen, region_names=names, channel_names=chans, h=h, synthetic=False)


def get_anatomy(prefer_real: bool = True, **synthetic_kw) -> Anatomy:
    """Anatomia vera se disponibile, altrimenti sintetica (e lo dice in `.synthetic`)."""
    if prefer_real:
        try:
            return load_real_anatomy()
        except (FileNotFoundError, OSError):
            pass
    return synthetic_anatomy(**synthetic_kw)
