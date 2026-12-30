"""Dalle epoche pulite alle misure per soggetto, e scrittura del file dei dati.

Formato del file (npz), uguale per LEMON e per i dati finti:
    log_psd (S, F, C), imcoh (S, F, C, C) = |parte immaginaria|, recoh (S, F, C, C) = parte reale,
    n_epochs (S,), freqs (F,), subjects (S,), ch_names (C,)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..misure import spettro
from . import pulizia


def misure_soggetto(E_uv: np.ndarray, fs: float, freqs=spettro.FREQS) -> dict:
    """Epoche (n_ep, n_ch, n_campioni) -> log-spettro, parte immaginaria e reale della coerenza sui bin esatti."""
    f, S = spettro.cross_spettro_epoche(E_uv, fs)
    idx = np.array([int(np.argmin(np.abs(f - g))) for g in freqs])
    if not np.allclose(f[idx], freqs):
        raise ValueError("la griglia richiesta non coincide con i bin delle epoche")
    S = S[idx]
    C = spettro.coerenza(S)
    nc = C.shape[1]
    C[:, np.arange(nc), np.arange(nc)] = 0.0
    return dict(log_psd=np.log(np.real(np.einsum("fii->fi", S))), imcoh=np.abs(C.imag).astype(np.float32),
                recoh=C.real.astype(np.float32), n_epochs=E_uv.shape[0])


def salva(percorso, soggetti: list, nomi: list, canali: list, freqs=spettro.FREQS):
    percorso = Path(percorso)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    np.savez(percorso, **{k: np.stack([s[k] for s in soggetti]) for k in ("log_psd", "imcoh", "recoh")},
             n_epochs=np.array([s["n_epochs"] for s in soggetti]), freqs=freqs, subjects=np.array(nomi),
             ch_names=np.array(canali))


def _uno(args):
    cartella, minimo, opzioni = args
    try:
        r = pulizia.load_subject_ec(cartella, **opzioni)
    except Exception as e:                                   # noqa: BLE001 - un soggetto rotto non ferma il gruppo
        return Path(cartella).name, f"errore: {type(e).__name__}: {e}"
    if r["n_kept"] < minimo:
        return Path(cartella).name, f"solo {r['n_kept']} epoche buone"
    return Path(cartella).name, dict(misure_soggetto(r["E"], r["fs"]), ch_names=r["ch_names"])


def estrai_lemon(radice, lista_soggetti, uscita, minimo_epoche: int = 30, processi: int = 1, avanzamento=None, **opzioni):
    """Pulisce tutti i soggetti della lista e scrive il file dei dati. Ritorna (usati, saltati)."""
    ids = [l.strip() for l in open(lista_soggetti, encoding="utf-8") if l.strip() and not l.startswith("#")]
    cartelle = [Path(radice) / s for s in ids]
    mancanti = [c.name for c in cartelle if not c.exists()]
    if mancanti:
        raise FileNotFoundError(f"cartelle soggetto mancanti ({len(mancanti)}): {mancanti[:5]} in {radice}")
    lavori = [(str(c), minimo_epoche, opzioni) for c in cartelle]
    ex = ProcessPoolExecutor(processi) if processi > 1 else None
    buoni, nomi, saltati, canali = [], [], [], None
    for i, (nome, r) in enumerate(ex.map(_uno, lavori) if ex else map(_uno, lavori), 1):
        if isinstance(r, str):
            saltati.append((nome, r))
        elif canali is not None and r["ch_names"] != canali:
            saltati.append((nome, "lista canali diversa"))
        else:
            canali = r["ch_names"]
            buoni.append(r)
            nomi.append(nome)
        if avanzamento:
            avanzamento(i, len(lavori))
    if ex:
        ex.shutdown()
    if not buoni:
        raise RuntimeError("nessun soggetto utilizzabile")
    salva(uscita, buoni, nomi, canali)
    return nomi, saltati
