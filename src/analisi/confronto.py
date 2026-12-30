"""Quanto il modello somiglia a un gruppo di persone: stesse misure per ogni fit, ablazione e controllo."""
from __future__ import annotations

import numpy as np
import torch

from ..fit.errore import bersaglio, errori
from ..misure import picco, spettro
from ..modello.rete import staccati


def correlazione(a, b) -> float:
    a, b = np.ravel(a), np.ravel(b)
    if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def aic_bic(residui: list, k: int) -> tuple[float, float]:
    """Assunzioni (da dichiarare): errori gaussiani e indipendenti, n = numero di valori confrontati (li
    sovrastima: canali e frequenze sono correlati), k = tutti i parametri liberi."""
    lnL, n = 0.0, 0
    for r in residui:
        m = r.size
        lnL += -0.5 * m * (np.log(2 * np.pi * max(float(np.mean(r ** 2)), 1e-30)) + 1)
        n += m
    return float(2 * k - 2 * lnL), float(k * np.log(n) - 2 * lnL)


def valuta(rete, par, gruppo, freqs, tetto, temperatura: float = 1.0) -> tuple[dict, dict]:
    """(metriche, vettori del modello) sul gruppo dato."""
    b = bersaglio(gruppo, freqs, tetto, rete.device)
    with torch.no_grad():
        f = staccati(par.fisici(temperatura))
        lp, ecc = rete.osserva(rete.spettro_sensori(f), par.p["log_guadagno2"], par.p["log_fondo"], b.n_epoche)
        s, y = errori(lp, ecc, b)
    lp, ecc = lp.cpu().numpy(), ecc.cpu().numpy()
    i, j = b.coppie
    mod, dat = ecc[:, i, j], gruppo.eccesso[:, i, j]
    alfa = spettro.maschera(freqs, "alfa")
    globale = lambda x: np.log(np.exp(x).mean(axis=1))
    res_s = lp - gruppo.log_psd
    aic, bic = aic_bic([res_s, mod - dat], par.n_liberi())
    m = dict(punteggio=float(s / b.tetto_spettro + y / b.tetto_sincronia),
             errore_spettro=float(s / b.tetto_spettro), errore_sincronia=float(y / b.tetto_sincronia),
             fattore_spettro=float(np.exp(np.sqrt(np.mean(res_s ** 2)))),
             fattore_spettro_globale=float(np.exp(np.sqrt(np.mean((globale(lp) - globale(gruppo.log_psd)) ** 2)))),
             mappa_alfa=correlazione(mod[alfa].mean(0), dat[alfa].mean(0)),
             mappa_media=float(np.mean([correlazione(mod[spettro.maschera(freqs, k)].mean(0), dat[spettro.maschera(freqs, k)].mean(0))
                                        for k in ("delta", "theta", "alfa", "beta")])),
             forza_sincronia=float(mod.mean() / dat.mean()) if abs(dat.mean()) > 1e-9 else 0.0,
             picchi_canali=picco.concordanza(freqs, lp, gruppo.log_psd),
             picco_globale_modello=picco.picco_globale(freqs, lp), picco_globale_dati=picco.picco_globale(freqs, gruppo.log_psd),
             errore_spettro_sd_soggetti=float(np.std([np.sqrt(np.mean((lp - x) ** 2)) for x in gruppo.log_psd_soggetti])),
             aic=aic, bic=bic, parametri=par.n_liberi())
    return m, dict(log_psd=lp, eccesso=ecc)


def realistico(m: dict, tetto_dati: dict, soglie: dict) -> dict:
    """Soglie provvisorie. `tetto_dati`: fattore di spettro e correlazione della mappa tra le due meta' dei dati."""
    lo, hi = soglie["forza"]
    return dict(spettro=m["fattore_spettro"] <= tetto_dati["fattore_spettro"] * (1 + soglie["spettro_sopra_tetto"]),
                sincronia=m["mappa_alfa"] >= soglie["sincronia_quota_del_tetto"] * tetto_dati["mappa_alfa"]
                and lo <= m["forza_sincronia"] <= hi,
                picco=not np.isfinite(m["picchi_canali"]) or m["picchi_canali"] >= soglie["picchi"])


def tetto_dati(meta_a, meta_b, freqs) -> dict:
    i, j = np.triu_indices(meta_a.log_psd.shape[1], 1)
    alfa = spettro.maschera(freqs, "alfa")
    return dict(fattore_spettro=float(np.exp(np.sqrt(np.mean((meta_a.log_psd - meta_b.log_psd) ** 2)))),
                mappa_alfa=correlazione(meta_a.eccesso[alfa].mean(0)[i, j], meta_b.eccesso[alfa].mean(0)[i, j]))


def tabella(righe: list[dict], colonne: list[str]) -> str:
    def cella(v):
        if isinstance(v, float):
            return "-" if not np.isfinite(v) else f"{v:.3g}"
        return str(v)

    out = ["| " + " | ".join(colonne) + " |", "|" + "---|" * len(colonne)]
    return "\n".join(out + ["| " + " | ".join(cella(r.get(c, "")) for c in colonne) + " |" for r in righe])
