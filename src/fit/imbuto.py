"""Ricerca a imbuto con Levenberg-Marquardt: l'unico modo in cui si fa un fit.

1. Molte partenze a caso (stabili), pochi passi ciascuna; meta' con lo spettro lisciato, che allarga il bacino.
2. Le migliori continuano; poche arrivano in fondo, senza lisciatura.
3. Salti: si disturbano le migliori e si riottimizza, per passare al minimo vicino.
4. Solo con beta "tipi": la temperatura scende a gradini, ogni regione sceglie il suo tipo e si rifinisce.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from ..modello.parametri import Parametri
from ..utili.monitor import TAPPE
from . import lm


def partenza(rete, b, livelli, esplorazione, rng, n_tipi: int = 4) -> Parametri | None:
    """Una partenza stabile negli intervalli di esplorazione, col guadagno gia' allineato ai dati."""
    E = esplorazione
    for _ in range(200):
        u = rng.random(4)
        ini = dict(G=float(E["G"][1] * 10 ** (-3 * u[0])), spinta=float(E["spinta"][0] + u[1] * (E["spinta"][1] - E["spinta"][0])),
                   scala_tempo=float(E["scala_tempo"][0] * (E["scala_tempo"][1] / E["scala_tempo"][0]) ** u[2]),
                   beta=float(0.02 + 0.8 * u[3]), guadagno=1.0, fondo=1e-9)
        par = Parametri(rete.nodo, rete.Cn.cpu().numpy(), livelli, ini, n_tipi, int(rng.integers(1_000_000)), rete.device)
        rete.azzera()
        try:
            if not rete.stabile(par.fisici()):
                continue
            with torch.no_grad():
                par.p["log_fondo"].fill_(-60.0)
                lp, _ = rete.osserva(rete.spettro_sensori(par.fisici()), par.p["log_guadagno2"], par.p["log_fondo"], b.n_epoche)
                par.p["log_guadagno2"] += torch.median(b.log_psd - lp)
                par.p["log_fondo"].fill_(float(b.log_psd.min()) - 2.0)
            if torch.isfinite(lm.residui(rete, par, b)).all():
                return par
        except RuntimeError:
            pass
    return None


def cerca(rete, b, livelli, esplorazione, intervalli, cfg_fit: dict, seed: int = 69, n_tipi: int = 4,
          salva=None, diario=None) -> list[dict]:
    """Ritorna [{errore, passi, par, temperatura}] dal migliore, e in ogni voce `storia` (errore migliore dopo ogni
    ottimizzazione).

    `salva` = file in cui si annota ogni ottimizzazione finita: rilanciando con lo stesso file si riprende da li'
    (le partenze sono deterministiche). `diario` = dove si racconta l'avanzamento (utili/monitor.py)."""
    c, temp = cfg_fit["imbuto"], cfg_fit["temperatura"]
    opz = cfg_fit["jacobiana"]
    tipi = livelli.get("beta") == "tipi"
    extra = (cfg_fit["peso_regioni"], cfg_fit["peso_limiti"], intervalli)
    rng = np.random.default_rng(seed)
    Cn = rete.Cn.cpu().numpy()

    firma = repr((rete.nodo.NOME, rete.n, sorted(c.items()), sorted(livelli.items()), seed, n_tipi,
                  sorted(temp.items()) if tipi else None, opz["precisione"]))
    fatte = {}
    if salva is not None and os.path.exists(salva):
        letto = torch.load(salva, weights_only=False)
        if letto["firma"] != firma:
            raise ValueError(f"{salva} viene da un fit con impostazioni diverse: cambiare nome o cancellarlo")
        fatte = letto["fatte"]

    n_medie = max(int(c["tieni"]), c["partenze"] // 8)
    quante = dict(partenze=int(c["partenze"]), medie=n_medie, lunghe=int(c["tieni"]),
                  salti=int(c["giri"] * c["genitori"] * c["figli"]), ultima=3)
    totale = (c["partenze"] * c["brevi"] + n_medie * c["medie"] + c["tieni"] * c["lunghe"]
              + quante["salti"] * c["medie"] + quante["ultima"] * c["lunghe"])                 # passi, tetto
    if tipi:
        totale += c["tieni"] * ((temp["gradini"] - 1) * temp["passi"] + c["lunghe"])
    conto = dict(n=0, passi=0, nuovi=0, secondi=0.0, migliore=float("inf"), tappa=0, in_tappa=0, di_tappa=1)
    storia, errori_partenze = [], []

    def racconta(forza=False, **altro):
        if diario is None:
            return
        resta = None
        if conto["nuovi"]:
            resta = max(totale - conto["passi"], 0) * conto["secondi"] / conto["nuovi"]
        diario.scrivi(forza, tappa=conto["tappa"] + 1, tappe=len(TAPPE) if tipi else len(TAPPE) - 1,
                      nome_tappa=TAPPE[conto["tappa"]], in_tappa=conto["in_tappa"], di_tappa=conto["di_tappa"],
                      frazione=min(conto["passi"] / totale, 1.0), resta_s=resta,
                      migliore=conto["migliore"] if np.isfinite(conto["migliore"]) else None,
                      storia=storia, errori_partenze=errori_partenze, **altro)

    def entra(tappa: int, di: int):
        conto.update(tappa=tappa, in_tappa=0, di_tappa=max(di, 1))
        if diario is not None:
            diario.nota(f"tappa {tappa + 1}: {TAPPE[tappa]} ({di} ottimizzazioni)")

    def annota(out):
        conto["in_tappa"] += 1
        if out:
            conto["migliore"] = min(conto["migliore"], out["errore"])
        if np.isfinite(conto["migliore"]):
            storia.append(float(conto["migliore"]))
        if conto["tappa"] == 0 and out:
            errori_partenze.append(float(out["errore"]))

    def vai(par, passi, liscio, T=1.0):
        chiave, rete.v = conto["n"], None
        conto["n"] += 1
        conto["passi"] += passi
        if chiave in fatte:
            x = fatte[chiave]
            out = None
            if x is not None:
                par.carica(x["stato"], par.duro)
                out = dict(errore=x["errore"], passi=x["passi"], par=par, liscio=x["liscio"], temperatura=T)
            annota(out)
            return out
        t0 = time.time()
        try:
            fatti = [0]

            def battito(i, costo, mu):                       # segno di vita durante le ottimizzazioni lunghe
                fatti[0] = i + 1
                racconta(passo=i + 1, di_passi=passi, errore_ora=costo)

            lm.fit(rete, par, b, passi, traccia=battito, liscio=liscio, extra=extra, temperatura=T,
                   lotto=opz["lotto"], precisione=opz["precisione"])
            r = lm.residui(rete, par, b, extra=extra, temperatura=T)          # errore in doppia, senza lisciatura
            out = dict(errore=float(r @ r), passi=fatti[0], par=par, liscio=liscio > 0, temperatura=T)
        except RuntimeError as e:
            if lm.guasto(e):
                raise
            out = None
        fatte[chiave] = None if out is None else dict(errore=out["errore"], passi=out["passi"], liscio=out["liscio"],
                                                      stato=par.stato())
        if salva is not None:
            torch.save(dict(firma=firma, fatte=fatte), f"{salva}.tmp")
            os.replace(f"{salva}.tmp", salva)
        conto["nuovi"] += passi
        conto["secondi"] += time.time() - t0
        annota(out)
        racconta()
        return out

    def migliori(elenco, n):
        return sorted((x for x in elenco if x), key=lambda x: x["errore"])[:n]

    entra(0, quante["partenze"])
    brevi = []
    for k in range(int(c["partenze"])):
        par = partenza(rete, b, livelli, esplorazione, rng, n_tipi)
        if par is not None:
            brevi.append(vai(par, c["brevi"], c["liscio"][0] if k % 2 else 0.0))
    tieni = int(c["tieni"])
    scelte = migliori(brevi, n_medie)
    entra(1, len(scelte))
    medie = [vai(x["par"], c["medie"], c["liscio"][1] if x["liscio"] else 0.0) for x in scelte]
    scelte = migliori(medie, tieni)
    entra(2, len(scelte))
    cima = migliori([vai(x["par"], c["lunghe"], 0.0) for x in scelte], tieni)
    entra(3, quante["salti"])
    for _ in range(int(c["giri"])):
        figli = []
        for genitore in cima[: int(c["genitori"])]:
            x0 = lm.vettore(genitore["par"])
            for _ in range(int(c["figli"])):
                par = Parametri(rete.nodo, Cn, livelli, dict(G=1.0, spinta=1.0, scala_tempo=1.0, beta=0.3,
                                guadagno=1.0, fondo=1e-9), n_tipi, 0, rete.device)
                for _ in range(20):
                    lm.scrivi(par, x0 + c["raggio"] * torch.as_tensor(rng.standard_normal(x0.numel()), device=x0.device))
                    rete.azzera()
                    if rete.stabile(par.fisici()):
                        figli.append(vai(par, c["medie"], 0.0))
                        break
        cima = migliori(cima + figli, tieni)
    entra(4, min(3, len(cima)))
    cima = migliori([vai(x["par"], c["lunghe"], 0.0) for x in cima[:3]] + cima[3:], tieni)

    if tipi:
        entra(5, len(cima) * temp["gradini"])
        finali = []
        for x in cima:
            par, out = x["par"], x
            for T in np.geomspace(temp["iniziale"], temp["finale"], int(temp["gradini"]))[1:]:
                out = vai(par, temp["passi"], 0.0, float(T)) or out
            par.indurisci()                                    # ogni regione prende il suo tipo piu' forte
            finali.append(vai(par, c["lunghe"], 0.0, float(temp["finale"])))
        cima = migliori(finali, tieni)
    racconta(True)
    for x in cima:
        x["storia"] = storia
    return cima
