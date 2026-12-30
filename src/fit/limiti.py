"""Limiti dei parametri: penalita' MORBIDA. Zero dentro l'intervallo (allargato), cresce col quadrato fuori."""
from __future__ import annotations

import torch

ALLARGAMENTO = 0.15


def intervalli(cfg_limiti: dict, nodo: str, allargamento: float = ALLARGAMENTO) -> dict:
    """{nome: (lo, hi, ampiezza originale)}; i parametri senza intervallo non sono penalizzati."""
    out = {}
    for nome, v in (cfg_limiti.get(nodo) or {}).items():
        if v.get("min") is None or v.get("max") is None:
            continue
        lo, hi = float(v["min"]), float(v["max"])
        ampio = hi - lo
        out[nome] = (lo - allargamento * ampio, hi + allargamento * ampio, ampio)
    return out


def _valori(fisici: dict) -> dict:
    return {**{k: fisici[k] for k in ("G", "spinta", "scala_tempo")}, **fisici["costanti"]}


def penalita(fisici: dict, limiti: dict) -> torch.Tensor:
    tot = torch.zeros((), dtype=torch.float64, device=fisici["spinta"].device)
    for nome, x in _valori(fisici).items():
        if nome in limiti:
            lo, hi, ampio = limiti[nome]
            tot = tot + ((torch.relu(lo - x) + torch.relu(x - hi)) / ampio).pow(2).mean()
    return tot


def fuori(fisici: dict, limiti: dict) -> list[dict]:
    """Quali parametri escono dall'intervallo e di quanto (in frazioni dell'ampiezza)."""
    out = []
    for nome, x in _valori(fisici).items():
        if nome in limiti:
            lo, hi, ampio = limiti[nome]
            x = x.detach().reshape(-1)
            quanto = ((torch.relu(lo - x) + torch.relu(x - hi)) / ampio)
            if float(quanto.max()) > 0:
                out.append(dict(parametro=nome, regioni=int((quanto > 0).sum()), massimo=float(quanto.max()),
                                valori=f"{float(x.min()):.4g} .. {float(x.max()):.4g}"))
    return out
