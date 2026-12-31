"""Levenberg-Marquardt: l'errore e' una somma di quadrati e i parametri sono pochi, quindi si usa la Jacobiana
dei residui (fit/jacobiana.py) invece del solo gradiente. Un passo si accetta solo se l'errore scende e la rete
resta stabile; altrimenti si aumenta lo smorzamento (passo piu' corto e piu' vicino al gradiente)."""
from __future__ import annotations

import numpy as np
import torch

from ..modello.parametri import SD_REGIONI
from .errore import fondo_massimo
from .jacobiana import jacobiana


def vettore(par) -> torch.Tensor:
    """I soli parametri che il fit muove, in fila."""
    return torch.cat([p.detach().reshape(-1) for p in par.liberi().values()])


def scrivi(par, x) -> None:
    i = 0
    with torch.no_grad():
        for p in par.liberi().values():
            p.copy_(x[i:i + p.numel()].reshape(p.shape))
            i += p.numel()


def nucleo(n: int, larghezza: float, x) -> torch.Tensor:
    """Matrice (n, n) di lisciatura gaussiana in frequenza, larghezza in campioni."""
    i = torch.arange(n, dtype=x.dtype, device=x.device)
    K = torch.exp(-0.5 * ((i[:, None] - i[None]) / larghezza) ** 2)
    return K / K.sum(1, keepdim=True)


def in_singola(f: dict) -> dict:
    out = {k: v.float() for k, v in f.items() if k != "costanti"}
    out["costanti"] = {k: v.float() for k, v in f["costanti"].items()}
    return out


def penalita(par, f, extra) -> list:
    """Le stesse penalita' della discesa del gradiente, scritte come residui. `extra` = (peso_regioni,
    peso_limiti, intervalli)."""
    peso_reg, peso_lim, intervalli = extra
    out = []
    regioni = [(n, x) for n, x in par.p.items() if n.startswith("sc_")]
    for n, x in regioni:
        sd = SD_REGIONI.get(n[3:], SD_REGIONI["costanti"])
        out.append(((x - x.mean()) / sd).reshape(-1) * (peso_reg / (len(regioni) * x.numel())) ** 0.5)
    for n, x in {**{k: f[k] for k in ("G", "spinta", "scala_tempo")}, **f["costanti"]}.items():
        if n in intervalli:
            lo, hi, ampio = intervalli[n]
            out.append(((torch.relu(lo - x) + torch.relu(x - hi)) / ampio).reshape(-1) * (peso_lim / x.numel()) ** 0.5)
    return out


def residui(rete, par, b, liscio: float = 0.0, extra=None, precisione: str = "doppia",
            temperatura: float = 1.0) -> torch.Tensor:
    """La somma dei quadrati e' esattamente spettro/tetto + sincronia/tetto (piu' le penalita' di `extra`)."""
    with torch.no_grad():
        f = par.fisici(temperatura)
        lg, lf = par.p["log_guadagno2"], par.p["log_fondo"]
        if precisione == "singola":                  # equilibrio in doppia (poco lavoro), spettro in singola
            v = rete.punto_fisso(rete.contesto(f))
            r, f1 = rete.in_singola(), in_singola(f)
            Sx, lg, lf = r.spettro_da(v.float(), r.contesto(f1), f1), lg.float(), lf.float()
        else:
            r, Sx = rete, rete.spettro_sensori(f)
        lp, ecc = r.osserva(Sx, lg, lf, b.n_epoche)
        return residui_da(par, f, lp, ecc, b, liscio, extra)


def residui_da(par, f, lp, ecc, b, liscio: float = 0.0, extra=None) -> torch.Tensor:
    i, j = b.coppie
    ds, dy = lp - b.log_psd, ecc[:, i, j] - b.eccesso
    if liscio > 0:                       # picchi piu' larghi: il bacino si allarga; poi la lisciatura si toglie
        K = nucleo(ds.shape[0], liscio, ds)
        ds, dy = K @ ds, K @ dy
    s = ds * torch.sqrt(b.pesi[:, None] / (lp.shape[1] * b.tetto_spettro))
    y = dy * torch.sqrt(b.pesi[:, None] / (b.eccesso.shape[1] * b.tetto_sincronia))
    altri = [] if extra is None else penalita(par, f, extra)
    return torch.cat([s.reshape(-1), y.reshape(-1), *altri])


def fit(rete, par, b, iterazioni: int = 100, traccia=None, liscio: float = 0.0, extra=None, lotto: int = 32,
        precisione: str = "singola", temperatura: float = 1.0) -> float:
    """Modifica `par` sul posto; ritorna l'errore finale.

    A ogni passo accettato si ricalcola la Jacobiana; se il passo e' rifiutato si riusa la stessa e si aumenta
    lo smorzamento. `precisione` vale per spettri e Jacobiana (l'equilibrio e la stabilita' sono sempre in doppia)."""
    rete.azzera()
    if not rete.stabile(par.fisici(temperatura)):
        raise RuntimeError("il punto di partenza e' instabile")
    r = residui(rete, par, b, liscio, extra, precisione, temperatura)
    costo, mu, fermi = float(r @ r), 1e-2, 0
    for it in range(iterazioni):
        x, v = vettore(par), rete.v.clone()
        J = jacobiana(rete, par, b, liscio, extra, residui_da, lotto, precisione, temperatura)
        g, H = J.T @ r, J.T @ J
        D = torch.diag(H).clamp_min(1e-6 * float(torch.diag(H).max()) + 1e-12)
        preso = False
        for _ in range(12):
            passo = -torch.linalg.solve(H + mu * torch.diag(D), g)
            passo *= min(1.0, 1.0 / (float(passo.abs().max()) + 1e-12))      # al massimo 1 per parametro
            scrivi(par, x + passo)
            with torch.no_grad():
                par.p["log_fondo"].clamp_(max=fondo_massimo(b))
            rete.v = v.clone()
            try:
                rn = residui(rete, par, b, liscio, extra, precisione, temperatura)
                nuovo = float(rn @ rn)
                if np.isfinite(nuovo) and nuovo < costo and rete.stabile(par.fisici(temperatura)):
                    preso = True
                    break
            except RuntimeError as e:
                if guasto(e):
                    raise
            mu *= 4.0
        if not preso:
            scrivi(par, x)
            rete.v = v
            break
        calo = (costo - nuovo) / costo
        r, costo, mu = rn, nuovo, max(mu / 3.0, 1e-7)
        if traccia:
            traccia(it, costo, mu)
        fermi = fermi + 1 if calo < 1e-4 else 0
        if fermi >= 5:
            break
    return costo


def guasto(e) -> bool:
    """Errori della macchina (GPU), che non vanno scambiati per un passo andato male."""
    return "CUDA" in str(e) or "out of memory" in str(e)
