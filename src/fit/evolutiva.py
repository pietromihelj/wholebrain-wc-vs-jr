"""Ricerca evolutiva (CMA-ES) sui parametri GLOBALI, per trovare i punti di partenza del gradiente.

Una nuvola gaussiana (centro, ampiezza, forma) genera candidati; il centro si sposta verso i migliori e la forma si
allunga nelle direzioni che hanno funzionato. Un candidato instabile va in fondo alla classifica: nessun ritorno
indietro. Si cercano G, spinta, scala temporale, beta e le costanti del nodo (se addestrabili), con le regioni tutte
uguali; guadagno e fondo si aggiustano per ogni candidato. Riferimento: Hansen, "The CMA Evolution Strategy".
"""
from __future__ import annotations

import math

import numpy as np

from ..modello.parametri import Parametri
from ..modello.rete import staccati
from . import limiti as lim
from .partenze import valuta_punto


def cma_es(valuta, accetta, x0: np.ndarray, sigma: float, popolazione: int, generazioni: int, rng) -> None:
    """Minimizza `valuta(x)`. `accetta(x)` (costosa) si chiede solo ai candidati che entrerebbero tra i migliori."""
    n, lam = x0.size, int(popolazione)
    mu = lam // 2
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mu_eff = 1.0 / (w ** 2).sum()
    cs = (mu_eff + 2) / (n + mu_eff + 5)
    ds = 1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + cs
    cc = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
    c1 = 2 / ((n + 1.3) ** 2 + mu_eff)
    cmu = min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
    attesa = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, C, ps, pc = x0.astype(float).copy(), np.eye(n), np.zeros(n), np.zeros(n)
    for g in range(int(generazioni)):
        val, B = np.linalg.eigh(C)
        D = np.sqrt(np.clip(val, 1e-20, None))
        Y = (rng.standard_normal((lam, n)) * D) @ B.T                    # passi ~ N(0, C)
        X = m + sigma * Y
        costi = np.array([valuta(x) for x in X])
        buoni = []
        for i in np.argsort(costi):
            if len(buoni) == mu or not np.isfinite(costi[i]):
                break
            if accetta(X[i]):
                buoni.append(i)
        if not buoni:                                                    # tutti instabili: nuvola piu' stretta
            sigma *= 0.5
            continue
        pesi = w[:len(buoni)] / w[:len(buoni)].sum()
        passo = pesi @ Y[buoni]
        m = m + sigma * passo
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mu_eff) * (B @ ((B.T @ passo) / D))
        h = float(np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * attesa)
        pc = (1 - cc) * pc + h * math.sqrt(cc * (2 - cc) * mu_eff) * passo
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - h) * cc * (2 - cc) * C)
             + cmu * (Y[buoni].T * pesi) @ Y[buoni])
        C = (C + C.T) / 2
        sigma *= math.exp(min(0.6, (cs / ds) * (np.linalg.norm(ps) / attesa - 1)))


def spazio(nodo, livelli: dict, intervalli: dict, limiti: dict) -> list[tuple]:
    """[(nome, basso, alto, "log" | "lineare")]: la ricerca lavora in coordinate tra 0 e 1."""
    g_hi, (p_lo, p_hi), (k_lo, k_hi) = intervalli["G"][1], intervalli["spinta"], intervalli["scala_tempo"]
    out = []
    if livelli.get("G", "uno") == "uno":
        out.append(("G", g_hi * 1e-4, g_hi, "log"))
    out += [("spinta", max(p_lo, 1e-3), p_hi, "lineare"), ("scala_tempo", k_lo, k_hi, "log")]
    if livelli.get("beta") != "zero":
        out.append(("beta", 0.01, 0.9, "lineare"))
    if livelli.get("costanti", "fisso") != "fisso":
        for c, v in nodo.COSTANTI.items():
            lo, hi = limiti[c][:2] if c in limiti else (0.5 * v, 1.5 * v)
            out.append((c, max(lo, 1e-3), hi, "lineare"))
    return out


def valori(x: np.ndarray, dim: list) -> dict:
    u = np.clip(x, 0.0, 1.0)
    return {nome: float(lo * (hi / lo) ** t if tipo == "log" else lo + (hi - lo) * t)
            for (nome, lo, hi, tipo), t in zip(dim, u)}


def cerca(rete, bersaglio, livelli, intervalli: dict, limiti: dict, cfg: dict, n_partenze: int, pesi_err=(1.0, 1.0),
          peso_limiti: float = 100.0, seed: int = 69, avanzamento=None) -> list[dict]:
    """`cfg`: ricerche, popolazione, generazioni, sigma. Ritorna le partenze: il migliore di ogni ricerca, poi i
    migliori tra i punti lontani da quelli gia' presi."""
    dim = spazio(rete.nodo, livelli, intervalli, limiti)
    piatti = dict(G=livelli.get("G", "uno"), beta="zero" if livelli.get("beta") == "zero" else "uno", spinta="uno",
                  scala_tempo="uno", rumore="uno", costanti="uno" if livelli.get("costanti", "fisso") != "fisso" else "fisso")
    Cn = rete.Cn.cpu().numpy()
    ricerche, lam, gen = int(cfg["ricerche"]), int(cfg["popolazione"]), int(cfg["generazioni"])
    totale, fatti = ricerche * lam * gen, 0
    punti = []

    def fisici(ini):
        return staccati(Parametri(rete.nodo, Cn, piatti, ini, device=rete.device).fisici())

    for r in range(ricerche):
        rng = np.random.default_rng([seed, r])
        visti = {}

        def valuta(x):
            nonlocal fatti
            fatti += 1
            if avanzamento:
                avanzamento(min(fatti / totale, 1.0))
            ini = dict(dict(G=0.0, beta=0.2, guadagno=1.0, fondo=1e-6), **valori(x, dim))
            try:
                rete.azzera()
                f = fisici(ini)
                punteggio, g, fondo = valuta_punto(rete, bersaglio, f, pesi_err)
                punteggio += peso_limiti * float(lim.penalita(f, limiti))
            except RuntimeError:
                return math.inf
            fuori = float(((x - np.clip(x, 0, 1)) ** 2).sum())
            visti[x.tobytes()] = dict(ini, punteggio=punteggio, guadagno=g, fondo=fondo, ricerca=r, x=np.clip(x, 0, 1).tolist())
            return punteggio + 1e3 * fuori

        def accetta(x):
            c = visti[x.tobytes()]
            rete.azzera()
            if not rete.stabile(fisici(c)):
                return False
            punti.append(c)
            return True

        cma_es(valuta, accetta, rng.uniform(0.25, 0.75, len(dim)), float(cfg["sigma"]), lam, gen, rng)

    punti.sort(key=lambda c: c["punteggio"])
    scelti = []
    for r in range(ricerche):
        scelti += [c for c in punti if c["ricerca"] == r][:1]
    scelti = sorted(scelti, key=lambda c: c["punteggio"])[:n_partenze]
    for c in punti:
        if len(scelti) >= n_partenze:
            break
        if all(np.abs(np.array(c["x"]) - np.array(s["x"])).max() > 0.1 for s in scelti):
            scelti.append(c)
    return scelti
