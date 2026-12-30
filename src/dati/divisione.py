"""Divisione dei soggetti in train, validazione e test, e media di gruppo.

La divisione si salva in un file e non si cambia piu'. Il TEST si legge solo con `apri_test=True`, che usa
soltanto `scripts/test_finale.py`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..misure import sincronia

PARTI = ("train", "validazione", "test")


@dataclass
class Gruppo:
    log_psd: np.ndarray          # (F, C) media del gruppo
    eccesso: np.ndarray          # (F, C, C) sincronia corretta, media del gruppo
    n_epoche: np.ndarray         # (S,)
    log_psd_soggetti: np.ndarray  # (S, F, C)


def dividi(nomi, percorso, seed: int = 69, quote=(0.5, 0.25, 0.25)) -> dict:
    """Con 140 soggetti: 70 / 35 / 35. Se il file esiste si rilegge e si controlla che copra gli stessi soggetti."""
    percorso = Path(percorso)
    nomi = [str(n) for n in nomi]
    if percorso.exists():
        d = json.loads(percorso.read_text(encoding="utf-8"))
        if sorted(sum((d[p] for p in PARTI), [])) != sorted(nomi):
            raise ValueError(f"{percorso} divide soggetti diversi da quelli del file dei dati")
        return d
    ordine = np.random.default_rng(seed).permutation(len(nomi))
    n_tr, n_va = int(round(quote[0] * len(nomi))), int(round(quote[1] * len(nomi)))
    pezzi = np.split(ordine, [n_tr, n_tr + n_va])
    d = {p: sorted(nomi[i] for i in idx) for p, idx in zip(PARTI, pezzi)}
    percorso.parent.mkdir(parents=True, exist_ok=True)
    percorso.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def gruppo(dati, indici) -> Gruppo:
    return Gruppo(dati["log_psd"][indici].mean(0),
                  sincronia.eccesso_dati(dati["imcoh"][indici], dati["recoh"][indici], dati["n_epochs"][indici]),
                  np.asarray(dati["n_epochs"][indici]), np.asarray(dati["log_psd"][indici]))


def carica(percorso_dati, percorso_divisione, seed: int = 69, apri_test: bool = False) -> dict:
    """{"train", "validazione", "meta_a", "meta_b"} (le ultime due: meta' del train, per i tetti) piu' "freqs",
    "canali"; con `apri_test` anche "test"."""
    z = np.load(percorso_dati, allow_pickle=False)
    dati = {k: z[k] for k in z.files}
    nomi = [str(n) for n in dati["subjects"]]
    div = dividi(nomi, percorso_divisione, seed)
    idx = {p: np.array([nomi.index(n) for n in div[p]]) for p in PARTI}
    tr = np.random.default_rng(seed).permutation(idx["train"])
    out = dict(train=gruppo(dati, idx["train"]), validazione=gruppo(dati, idx["validazione"]),
               meta_a=gruppo(dati, tr[: len(tr) // 2]), meta_b=gruppo(dati, tr[len(tr) // 2:]),
               freqs=np.asarray(dati["freqs"], float), canali=[str(c) for c in dati["ch_names"]])
    if apri_test:
        out["test"] = gruppo(dati, idx["test"])
    return out
