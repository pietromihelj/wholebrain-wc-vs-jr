"""Rete Jansen-Rit lineare con parametri PER REGIONE, differenziabile (torch), per fit a gradiente.

Stesso modello di `network.py` + `linear_spectra.py` (verificato nei test), ma:
  - drive p_i, scala temporale k_i e ampiezza del rumore sigma_i diversi in ogni regione;
  - scritto in torch, cosi' il gradiente dell'errore rispetto a ~200 parametri si calcola in un colpo;
  - la sincronia (|coerenza immaginaria|) del modello passa per lo stesso stimatore dei dati (vedi `expected_abs`).

Algebra (JR, una incognita per regione v = y1 - y2, con s = i*w/k_i):
  h = eta / (1 - alpha*(gam - beta)),  eta = A a/(s+a)^2, alpha = eta S'(v),
  gam = eta C2 C1 S'(C1 y0),           beta = B b C4 C3 S'(C3 y0)/(s+b)^2
  rete:  (I - diag(h) G K diag(S'(v))) V = diag(h sigma/k) xi,   K_ij = Cn_ij exp(-i w tau_ij)
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import diagnostics as dg
from . import features
from .network import Network
from .nodes import JansenRit

PARAMS = ("drive", "time_scale", "sigma")
PRIOR_SD = dict(drive=0.3, time_scale=0.2, sigma=0.5)     # scarto log "normale" dal valore comune (PROPOSTA)
NODE = JansenRit()


def S(v):
    return 2.0 * NODE.e0 * torch.sigmoid(NODE.r * (v - NODE.v0))


def dS(v):
    q = torch.sigmoid(NODE.r * (v - NODE.v0))
    return 2.0 * NODE.e0 * NODE.r * q * (1.0 - q)


def expected_abs(mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """E|X| con X ~ N(mu, sd^2). Con un numero finito di epoche il modulo della coerenza immaginaria stimata e' > 0
    anche quando quella vera e' 0: il modello va confrontato coi dati DOPO la stessa distorsione."""
    return sd * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * (mu / sd) ** 2) + mu * torch.erf(mu / (sd * math.sqrt(2.0)))


class RegionalJR:
    """Operatore diretto: parametri fisici -> (PSD ai sensori, |coerenza immaginaria|) sulla griglia dei dati."""

    def __init__(self, Cn, D, L, freqs, v=5.0, window_s=2.0, n_epochs=None, device="cpu", df_fine=0.25):
        t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=device)
        self.device, self.Cn_np, self.D_np, self.v = device, np.asarray(Cn, float), np.asarray(D, float), v
        self.Cn, self.tau, self.L = t(Cn), t(D) * 1e-3 / v, t(L).to(torch.complex128)
        self.n, self.n_ch = self.Cn.shape[0], self.L.shape[0]
        freqs = np.asarray(freqs, float)
        self.freqs = freqs
        fine = np.arange(0.0, freqs.max() + 4.0 + df_fine, df_fine)
        q = np.full(fine.size, df_fine)
        q[[0, -1]] /= 2
        Kp = features.hann_kernel(freqs[:, None] - fine[None], window_s) * q
        Kn = features.hann_kernel(freqs[:, None] + fine[None], window_s) * q
        norm = (Kp + Kn).sum(1)[:, None]
        self.Kp, self.Kn = t(Kp / norm).to(torch.complex128), t(Kn / norm).to(torch.complex128)
        self.w = t(2 * np.pi * fine)
        phase = -self.w[:, None, None] * self.tau[None]
        self.K = self.Cn[None] * torch.polar(torch.ones_like(phase), phase)
        # gruppi di numero di epoche (per la distorsione della sincronia): 5 quantili
        ne = np.asarray([230] if n_epochs is None else n_epochs, float)
        self.n_ep = t(np.quantile(ne, [0.1, 0.3, 0.5, 0.7, 0.9]))
        self.v_last = None

    # ---------------------------------------------------------------- punto fisso
    def _residual(self, v, G, drive):
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        y0 = A / a * S(v)
        inp = G * (self.Cn @ S(v))
        return v - A / a * (drive + inp + 0.8 * C * S(C * y0)) + B / b * 0.25 * C * S(0.25 * C * y0)

    def _jacobian(self, v, G):
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        y0, d = A / a * S(v), dS(v)
        dy0 = A / a * d
        diag = 1.0 - A / a * 0.8 * C * C * dS(C * y0) * dy0 + B / b * (0.25 * C) ** 2 * dS(0.25 * C * y0) * dy0
        return torch.diag(diag) - A / a * G * self.Cn * d[None, :]

    def fixed_point(self, G, drive):
        """Newton senza gradiente dal punto precedente, poi un passo CON gradiente (derivata implicita esatta)."""
        if self.v_last is None:
            raise RuntimeError("manca il punto di partenza: chiamare init_fixed_point")
        with torch.no_grad():
            v = self.v_last.clone()
            res = self._residual(v, G, drive)
            for _ in range(50):
                if res.abs().max() < 1e-10:
                    break
                step = torch.linalg.solve(self._jacobian(v, G), res)
                lam = 1.0
                for _ in range(10):                                  # passo smorzato
                    vn = v - lam * step
                    rn = self._residual(vn, G, drive)
                    if rn.norm() < res.norm():
                        break
                    lam *= 0.5
                v, res = vn, rn
            if not res.abs().max() < 1e-6:
                raise RuntimeError("punto fisso non trovato")
            J = self._jacobian(v, G)
        self.v_last = v
        return v - torch.linalg.solve(J, self._residual(v, G, drive))

    def network(self, G: float, drive, time_scale) -> Network:
        """La stessa rete nel codice numpy (punto fisso iniziale, stabilita' e verifiche). Se il drive e' per regione il
        punto fisso viene calcolato qui (quello di `Network` vale solo per un drive comune)."""
        net = Network(model="jr", Cn=self.Cn_np, D=self.D_np, v=self.v, G=G, drive=drive, time_scale=time_scale,
                      sigma=1.0)
        if np.ndim(drive) == 1:
            A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
            d = torch.as_tensor(np.asarray(drive, float), device=self.device)
            with torch.no_grad():
                self.fixed_point(G, d)
                v = self.v_last
                y0 = A / a * S(v)
                y = np.zeros((self.n, 6))
                y[:, 0] = y0.cpu().numpy()
                y[:, 1] = (A / a * (d + G * (self.Cn @ S(v)) + 0.8 * C * S(C * y0))).cpu().numpy()
                y[:, 2] = (B / b * 0.25 * C * S(0.25 * C * y0)).cpu().numpy()
            net._fp = (y, True)
        return net

    def init_fixed_point(self, G: float, drive: float, time_scale: float = 1.0):
        y, _ = self.network(G, float(drive), time_scale).fixed_point()
        self.v_last = torch.as_tensor(y[:, 1] - y[:, 2], dtype=torch.float64, device=self.device)

    def stable(self, G: float, drive: np.ndarray, time_scale: np.ndarray) -> bool:
        """Criterio di Nyquist con ritardi (quello di `diagnostics`)."""
        try:
            net = self.network(G, drive, time_scale)
            return dg.nyquist_unstable_count(net, net._fp[0]) == 0
        except RuntimeError:
            return False

    # ---------------------------------------------------------------- spettri
    def cross_spectrum(self, G, drive, time_scale, sigma):
        """Cross-spettro ai sensori (nf, nc, nc) con guadagno 1 e senza fondo, visto attraverso la finestra dei dati."""
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        v = self.fixed_point(G, drive)
        y0 = A / a * S(v)
        s = (1j * self.w[:, None] / time_scale[None]).to(torch.complex128)
        eta = A * a / (s + a) ** 2
        alpha = eta * dS(v)
        gam = eta * 0.8 * C * C * dS(C * y0)
        beta = B * b * (0.25 * C) ** 2 * dS(0.25 * C * y0) / (s + b) ** 2
        h = eta / (1.0 - alpha * (gam - beta))
        M = torch.eye(self.n, dtype=torch.complex128, device=self.device) - h[:, :, None] * (G * self.K) * dS(v)[None, None, :]
        Q = self.L @ torch.linalg.solve(M, torch.diag_embed(h * (sigma / time_scale)[None]))
        Sx = 2.0 * Q @ Q.conj().transpose(1, 2)
        F = Sx.shape[0]
        flat = Sx.reshape(F, -1)
        return (self.Kp @ flat + self.Kn @ flat.conj()).reshape(-1, self.n_ch, self.n_ch)

    def observe(self, Sx, log_gain2, log_floor, only_bias=False):
        """(log PSD (nf, nc), |coerenza immaginaria| attesa (nf, nc, nc)) con guadagno, fondo e riferimento medio."""
        P = torch.eye(self.n_ch, dtype=torch.float64, device=self.device) - 1.0 / self.n_ch
        T = torch.exp(log_gain2) * Sx + torch.exp(log_floor) * P
        d = torch.diagonal(T, dim1=1, dim2=2).real
        coh = T / torch.sqrt(d[:, :, None] * d[:, None, :])
        re2 = coh.real.clamp(-1, 1) ** 2
        mu = coh.imag.abs() * (0.0 if only_bias else 1.0)       # only_bias: sincronia vera nulla, resta la distorsione
        ic = 0.0
        for n_ep in self.n_ep:
            sd = torch.sqrt(((1.0 - re2) / (2.0 * n_ep)).clamp_min(1e-6))
            ic = ic + expected_abs(mu, sd)
        return torch.log(d), ic / len(self.n_ep)


class Params:
    """Parametri liberi. Comuni: G, drive, time_scale, guadagno, fondo. Per regione: scarti log (media zero)."""

    def __init__(self, n, G, drive, time_scale, gain, floor, device="cpu", regional=True):
        s = lambda x: torch.tensor(float(x), dtype=torch.float64, device=device, requires_grad=True)
        self.log_G, self.log_drive, self.log_ts = s(math.log(G)), s(math.log(drive)), s(math.log(time_scale))
        self.log_gain2, self.log_floor = s(2 * math.log(gain)), s(math.log(max(floor, 1e-6)))
        self.dev = {k: torch.zeros(n, dtype=torch.float64, device=device, requires_grad=regional) for k in PARAMS}
        self.regional = regional

    def tensors(self):
        base = [self.log_G, self.log_drive, self.log_ts, self.log_gain2, self.log_floor]
        return base + (list(self.dev.values()) if self.regional else [])

    def centred(self, k):
        return self.dev[k] - self.dev[k].mean()

    def physical(self):
        return (torch.exp(self.log_G), torch.exp(self.log_drive + self.centred("drive")),
                torch.exp(self.log_ts + self.centred("time_scale")), torch.exp(self.centred("sigma")))

    def penalty(self):
        return sum(((self.centred(k) / PRIOR_SD[k]) ** 2).mean() for k in PARAMS) / len(PARAMS)


def channel_split(n_ch: int, every: int = 5):
    """Canali tenuti FUORI dal fit (uno ogni `every`) per la verifica."""
    test = np.arange(2, n_ch, every)
    return np.setdiff1d(np.arange(n_ch), test), test


def pair_masks(n_ch, train):
    """Coppie di canali (triangolo superiore): di fit (entrambi di fit) e di verifica (almeno uno fuori)."""
    up = np.triu(np.ones((n_ch, n_ch), bool), 1)
    tr = np.zeros(n_ch, bool)
    tr[train] = True
    both = np.outer(tr, tr)
    return up & both, up & ~both


def errors(log_psd, ic, target_log, target_ic, weights, train, pairs):
    """Errore dello spettro (canali di fit) e della sincronia (coppie di fit), pesati in frequenza."""
    spec = (weights * ((log_psd[:, train] - target_log[:, train]) ** 2).mean(1)).sum()
    sync = (weights * ((ic[:, pairs] - target_ic[:, pairs]) ** 2).mean(1)).sum()
    return spec, sync


def fit(model: RegionalJR, params: Params, target_log, target_ic, weights, train, n_iter=600, lr=0.02,
        w_sync=1.0, lam=0.05, check_every=20, callback=None):
    """Adam. Ogni `check_every` passi controlla la stabilita': se persa torna all'ultimo punto stabile e dimezza il passo.
    I due errori sono divisi per il loro valore di partenza, cosi' all'inizio pesano uguale."""
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=model.device)
    target_log, target_ic, weights = t(target_log), t(target_ic), t(weights / np.sum(weights))
    pairs = torch.as_tensor(pair_masks(model.n_ch, train)[0], device=model.device)
    train = torch.as_tensor(train, device=model.device)
    opt = torch.optim.Adam(params.tensors(), lr=lr)

    def is_stable():
        with torch.no_grad():
            G, drive, ts, _ = params.physical()
            model.fixed_point(G, drive)
            return model.stable(float(G), drive.cpu().numpy(), ts.cpu().numpy())

    def snapshot():
        return [p.detach().clone() for p in params.tensors()], model.v_last.clone()

    def restore(snap):
        with torch.no_grad():
            for p, q in zip(params.tensors(), snap[0]):
                p.copy_(q)
        model.v_last = snap[1].clone()

    if not is_stable():
        raise RuntimeError("il punto di partenza e' instabile")
    good, scale, history, reverts = snapshot(), None, [], 0
    for it in range(n_iter):
        try:
            G, drive, ts, sigma = params.physical()
            lp, ic = model.observe(model.cross_spectrum(G, drive, ts, sigma), params.log_gain2, params.log_floor)
            spec, sync = errors(lp, ic, target_log, target_ic, weights, train, pairs)
            if scale is None:
                scale = (float(spec.detach()), float(sync.detach()))
            loss = spec / scale[0] + w_sync * sync / scale[1] + lam * params.penalty()
            opt.zero_grad()
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in params.tensors()):
                raise RuntimeError("gradiente non finito")
            torch.nn.utils.clip_grad_norm_(params.tensors(), 10.0)
            opt.step()
            history.append((float(loss.detach()), float(spec.detach()), float(sync.detach())))
            bad = (it + 1) % check_every == 0 and not is_stable()
        except RuntimeError:
            bad = True
        if bad:
            restore(good)
            reverts += 1
            for g in opt.param_groups:
                g["lr"] *= 0.5
            opt.state.clear()
            if reverts > 8:
                break
            continue
        if (it + 1) % check_every == 0:
            good = snapshot()
        if callback:
            callback(it + 1, n_iter, history[-1] if history else None, reverts)
    if not is_stable():
        restore(good)
    return dict(history=np.array(history), reverts=reverts, scale=scale)
