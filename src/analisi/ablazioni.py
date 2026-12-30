"""Catalogo delle ablazioni: ognuna e' un cambiamento del modello, da rifittare con lo stesso budget."""
from __future__ import annotations

from ..utili.contesto import unisci

CATALOGO = {
    "rete": dict(parametri=dict(G="zero", beta="zero")),
    "connettoma_rimescolato": dict(connettoma=dict(struttura="rimescolato")),
    "connettoma_distanza": dict(connettoma=dict(struttura="distanza")),
    "connettoma_lineare": dict(connettoma=dict(scala="lineare")),
    "connettoma_log": dict(connettoma=dict(scala="log")),
    "ritardi_nulli": dict(ritardi="nulli"),
    "ritardi_uguali": dict(ritardi="uguali"),
    "beta_zero": dict(parametri=dict(beta="zero")),
    "spinta_uguale": dict(parametri=dict(spinta="uno")),
    "scala_uguale": dict(parametri=dict(scala_tempo="uno")),
    "rumore_uguale": dict(parametri=dict(rumore="uno")),
    "costanti_standard": dict(parametri=dict(costanti="fisso")),
}


def varianti(modello: dict, nomi: list, aggiunte: dict | None = None) -> dict:
    """{nome: modello}. Si saltano quelle che non cambiano nulla. `aggiunte`: varianti scritte a mano in config."""
    out = {}
    for nome in nomi:
        if nome not in CATALOGO:
            raise ValueError(f"ablazione sconosciuta: {nome}; disponibili: {', '.join(CATALOGO)}")
        m = unisci(modello, CATALOGO[nome])
        if m != modello:
            out[nome] = m
    for nome, cambi in (aggiunte or {}).items():
        out[nome] = unisci(modello, cambi)
    return out
