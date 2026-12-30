"""Legge la configurazione e prepara cio' che serve a tutte le fasi (anatomia, dati, cartella dei risultati)."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml

from ..anatomia import carica as anat
from .esecuzioni import RADICE, Esecuzione


def unisci(base: dict, sopra: dict | None) -> dict:
    """Copia di `base` con le chiavi di `sopra` sovrascritte, in profondita'."""
    out = copy.deepcopy(base)
    for k, v in (sopra or {}).items():
        out[k] = unisci(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def leggi_config(percorso, prova: bool = False) -> dict:
    percorso = Path(percorso)
    cfg = yaml.safe_load(percorso.read_text(encoding="utf-8"))
    lim = yaml.safe_load((percorso.parent / cfg.get("file_limiti", "limiti.yaml")).read_text(encoding="utf-8"))
    cfg["limiti"], cfg["esplorazione"] = lim["limiti"], lim["esplorazione"]
    mod = cfg.pop("prova", {})
    if prova:
        cfg = unisci(cfg, mod)
        cfg["risultati"] = cfg.get("risultati", "results") + "/prove"
    return cfg


class Contesto:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.run = Esecuzione(cfg, RADICE / cfg.get("risultati", "results"))
        d = cfg.get("dispositivo", "auto")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d
        if cfg.get("processori"):
            torch.set_num_threads(int(cfg["processori"]))
        self._anatomia = None

    @property
    def anatomia(self):
        if self._anatomia is None:
            a = self.cfg["anatomia"]
            if a["sorgente"] == "vera":
                self._anatomia = anat.vera(RADICE / a.get("radice", "data/external"))
            else:
                self._anatomia = anat.finta(a.get("regioni", 8), a.get("canali", 6), a.get("seme", 1))
        return self._anatomia

    def file_dati(self) -> tuple[Path, Path]:
        """(file delle misure, file della divisione dei soggetti)."""
        d = self.cfg["dati"]
        if d["sorgente"] == "lemon":
            return RADICE / d["file"], RADICE / Path(d["file"]).parent / "divisione.json"
        cartella = self.run.cartella("dati", "grezzi")
        return cartella / "finti.npz", cartella / "divisione.json"


def argomenti(descrizione: str):
    ap = argparse.ArgumentParser(description=descrizione)
    ap.add_argument("config", nargs="?", default=str(RADICE / "configs/pipeline.yaml"))
    ap.add_argument("--prova", action="store_true", help="versione minuscola con dati finti")
    return ap


def da_riga_di_comando(descrizione: str) -> Contesto:
    a = argomenti(descrizione).parse_args()
    return Contesto(leggi_config(a.config, a.prova))
