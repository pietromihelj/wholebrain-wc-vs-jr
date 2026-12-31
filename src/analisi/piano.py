"""Quali esperimenti prevede la configurazione, e a cosa serve ciascuno (in una frase, per il monitor)."""
from __future__ import annotations

import re

from ..utili.contesto import unisci
from . import ablazioni

SCOPI = {
    "completo": "Il modello intero: riesce a riprodurre l'EEG? È il riferimento per tutti gli altri.",
    "rete": "Serve che le regioni siano collegate? (tolto il connettoma)",
    "connettoma_rimescolato": "Conta chi è collegato con chi? (stessi pesi, collegamenti rimescolati)",
    "connettoma_distanza": "Basta la geometria al posto dell'anatomia vera? (collegate le regioni vicine)",
    "connettoma_lineare": "Conta la scala logaritmica dei pesi del connettoma?",
    "connettoma_log": "Cambia qualcosa usando la scala logaritmica dei pesi?",
    "ritardi_nulli": "Servono i ritardi di trasmissione tra le regioni?",
    "ritardi_uguali": "Conta che il ritardo dipenda dalla distanza?",
    "beta_zero": "Serve che il segnale tra regioni arrivi anche agli inibitori?",
    "spinta_uguale": "Serve che ogni regione abbia la sua spinta esterna?",
    "scala_uguale": "Serve che ogni regione abbia la sua velocità?",
    "rumore_uguale": "Serve che ogni regione abbia il suo rumore?",
    "costanti_standard": "Serve adattare le costanti interne del nodo?",
    "recupero": "Controllo del codice: su dati finti, il fit ritrova ciò che li ha generati?",
    "attorno": "Cosa succede spostando un parametro dal valore migliore?",
    "bacini": "Da quante partenze diverse si arriva a ciascuna soluzione?",
}


def scopo(cfg: dict, nome: str) -> str:
    for chiave, valori in (cfg.get("iperparametri") or {}).items():
        if nome in [f"{chiave.split('.')[-1]}_{v}" for v in valori]:
            return f"Quale valore conviene per {chiave}? (si sceglie in validazione)"
    return (cfg.get("scopi") or {}).get(nome) or SCOPI.get(nome) or "Variante scritta a mano nella configurazione."


def ripetizioni(cfg: dict, nome: str) -> int:
    """Quanti imbuti con semi diversi: servono a sapere quanto oscilla il risultato da solo."""
    r = cfg.get("ripetizioni") or {}
    if nome == "recupero":
        return 1
    if nome == "completo":
        return int(r.get("completo", 1))
    return int((r.get("extra") or {}).get(nome, r.get("altre", 1)))


def lavoro(cfg: dict, fase: str, nodo: str, nome: str, rip: int = 0, **altro) -> dict:
    sigla = re.sub(r"[^A-Za-z0-9_-]+", "-", nome)
    return dict(id=f"{nodo}_{sigla}_r{rip}", fase=fase, nodo=nodo, nome=nome, rip=rip, scopo=scopo(cfg, nome), **altro)


def iperparametri(cfg: dict):
    """(chiave, valore, nome, modello, fit) per ogni valore da provare."""
    for chiave, valori in (cfg.get("iperparametri") or {}).items():
        sezione, *resto = chiave.split(".")
        for v in valori:
            cambio = v
            for k in reversed(resto):
                cambio = {k: cambio}
            mod, cfg_fit = cfg["modello"], cfg["fit"]
            if sezione == "modello":
                mod = unisci(mod, cambio)
            elif sezione == "fit":
                cfg_fit = unisci(cfg_fit, cambio)
            else:
                raise ValueError(f"iperparametro {chiave!r}: deve cominciare con `modello.` o `fit.`")
            yield chiave, v, f"{resto[-1]}_{v}", mod, cfg_fit


def lavori(cfg: dict, fase: str, nodo: str) -> list[dict]:
    """Gli esperimenti di una fase per un nodo, nell'ordine in cui si eseguono."""
    def varianti(nome, mod, cfg_fit, **altro):
        return [lavoro(cfg, fase, nodo, nome, k, mod=mod, cfg_fit=cfg_fit, **altro) for k in range(ripetizioni(cfg, nome))]

    if fase == "fit":
        out = varianti("completo", cfg["modello"], cfg["fit"])
        for _, _, nome, mod, cfg_fit in iperparametri(cfg):
            out += varianti(nome, mod, cfg_fit)
        return out
    if fase == "ablazioni":
        out = varianti("completo", cfg["modello"], cfg["fit"])
        for nome, mod in ablazioni.varianti(cfg["modello"], cfg.get("ablazioni") or [], cfg.get("varianti")).items():
            out += varianti(nome, mod, cfg["fit"])
        return out
    if fase == "controlli":
        return [lavoro(cfg, fase, nodo, "recupero")] if cfg["controlli"].get("recupero", True) else []
    if fase in ("attorno", "bacini"):
        return [lavoro(cfg, fase, nodo, fase)]
    return []


def tutti(cfg: dict, fasi: list) -> list[dict]:
    visti, out = set(), []
    for nodo in cfg["nodi"]:
        for fase in ("controlli", "fit", "ablazioni", "attorno", "bacini"):
            if fase in fasi:
                for x in lavori(cfg, fase, nodo):
                    if x["id"] not in visti:
                        visti.add(x["id"])
                        out.append(x)
    return out
