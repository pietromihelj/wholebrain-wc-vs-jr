"""Rete lineare (Jansen-Rit o Wilson-Cowan) con parametri PER REGIONE, differenziabile (torch), per fit a gradiente.

Stesso modello di `network.py` + `linear_spectra.py` (verificato nei test), ma:
  - drive (p_i o P_i), scala temporale k_i e ampiezza del rumore sigma_i diversi in ogni regione;
  - PIPELINE IDENTICA per i due nodi: cambia solo il nodo (punto fisso, funzione di trasferimento);
  - scritto in torch, cosi' il gradiente dell'errore rispetto a ~200 parametri si calcola in un colpo;
  - la sincronia (|coerenza immaginaria|) del modello passa per lo stesso stimatore dei dati (vedi `expected_abs`).

Algebra WC (EEG = E): con s = i*w/k_i, f'_e, f'_i pendenze delle sigmoidi al punto fisso,
  D = tau_e s + 1 - f'_e c_ee + f'_e c_ei f'_i c_ie / (tau_i s + 1 + f'_i c_ii),  h = f'_e / D
  rete:  (I - diag(h) G K) V = diag(tau_e sigma / (k D)) xi

Algebra (JR, una incognita per regione v = y1 - y2, con s = i*w/k_i):
  h = eta / (1 - alpha*(gam - beta)),  eta = A a/(s+a)^2, alpha = eta S'(v),
  gam = eta C2 C1 S'(C1 y0),           beta = B b C4 C3 S'(C3 y0)/(s+b)^2
  rete:  (I - diag(h) G K diag(S'(v))) V = diag(h sigma/k) xi,   K_ij = Cn_ij exp(-i w tau_ij)
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc

from . import diagnostics as dg
from . import features
from .fitting import split_half_subjects, wide_bounds
from .network import Network
from .nodes import JansenRit, WilsonCowan

PARAMS = ("drive", "time_scale", "sigma")
PRIOR_SD = dict(drive=0.3, time_scale=0.2, sigma=0.5)     # scarto log "normale" dal valore comune (PROPOSTA)
NODE = JansenRit()
WC = WilsonCowan()
# I due errori sono divisi per queste costanti, UGUALI per WC e JR (ordine di grandezza dell'errore del fit a 3 parametri):
# cosi' la penalita' e il peso della sincronia significano la stessa cosa per i due modelli.
SCALE = (0.3, 0.0013)


def S(v):
    return 2.0 * NODE.e0 * torch.sigmoid(NODE.r * (v - NODE.v0))


def dS(v):
    q = torch.sigmoid(NODE.r * (v - NODE.v0))
    return 2.0 * NODE.e0 * NODE.r * q * (1.0 - q)


def expected_abs(mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """E|X| con X ~ N(mu, sd^2). Con un numero finito di epoche il modulo della coerenza immaginaria stimata e' > 0
    anche quando quella vera e' 0: il modello va confrontato coi dati DOPO la stessa distorsione."""
    return sd * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * (mu / sd) ** 2) + mu * torch.erf(mu / (sd * math.sqrt(2.0)))


class _Regional:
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
        self.set_epochs([230] if n_epochs is None else n_epochs)
        self.v_last = None

    def set_epochs(self, n_epochs):
        """Numeri di epoche dei soggetti a cui si confronta il modello: decidono la distorsione della sincronia."""
        q = np.quantile(np.asarray(n_epochs, float), [0.1, 0.3, 0.5, 0.7, 0.9])
        self.n_ep = torch.as_tensor(q, dtype=torch.float64, device=self.device)

    # ---------------------------------------------------------------- punto fisso
    def fixed_point(self, G, drive):
        """Newton senza gradiente dal punto precedente, poi un passo CON gradiente (derivata implicita esatta)."""
        if self.v_last is None:
            raise RuntimeError("manca il punto di partenza: chiamare init_fixed_point")
        with torch.no_grad():
            v = self._solve(self.v_last.clone(), G, drive)
            J = self._jacobian(v, G, drive)
        self.v_last = v
        return v - torch.linalg.solve(J, self._residual(v, G, drive))

    def _solve(self, v, G, drive):
        """Continuazione pseudo-transiente: (I/dt + J) passo = residuo. dt piccolo = si segue la dinamica (robusto),
        dt grande = Newton (veloce). Serve vicino a una piega, dove J e' quasi singolare e Newton da solo si incastra.
        Un equilibrio esiste sempre (sigmoidi limitate): se non lo si trova e' colpa del metodo, non del modello."""
        res = self._residual(v, G, drive)
        eye, dt = torch.eye(v.numel(), dtype=v.dtype, device=v.device), 1.0
        for _ in range(500):
            if res.abs().max() < 1e-10:
                break
            vn = v - torch.linalg.solve(eye / dt + self._jacobian(v, G, drive), res)
            rn = self._residual(vn, G, drive)
            if rn.norm() < 1.2 * res.norm():
                v, res, dt = vn, rn, min(dt * 2.0, 1e12)
            else:
                dt *= 0.25
        if not res.abs().max() < 1e-6:
            raise RuntimeError("punto fisso non trovato")
        return v

    def network(self, G: float, drive, time_scale) -> Network:
        """La stessa rete nel codice numpy (punto fisso iniziale, stabilita' e verifiche). Se il drive e' per regione il
        punto fisso viene calcolato qui (quello di `Network` vale solo per un drive comune)."""
        net = Network(model=self.model, Cn=self.Cn_np, D=self.D_np, v=self.v, G=G, drive=drive, time_scale=time_scale,
                      sigma=1.0)
        if np.ndim(drive) == 1:
            d = torch.as_tensor(np.asarray(drive, float), device=self.device)
            with torch.no_grad():
                self.fixed_point(G, d)
                net._fp = (self._node_state(self.v_last, G, d), True)
        return net

    def init_fixed_point(self, G: float, drive: float, time_scale: float = 1.0):
        y, _ = self.network(G, float(drive), time_scale).fixed_point()
        self.v_last = torch.as_tensor(self._reduced_state(y), dtype=torch.float64, device=self.device)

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
        state = self.fixed_point(G, drive)
        s = (1j * self.w[:, None] / time_scale[None]).to(torch.complex128)
        M, noise = self._linear(state, G, drive, s, time_scale, sigma)
        Q = self.L @ torch.linalg.solve(M, torch.diag_embed(noise))
        Sx = 2.0 * Q @ Q.conj().transpose(1, 2)
        flat = Sx.reshape(Sx.shape[0], -1)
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


class RegionalJR(_Regional):
    """Jansen-Rit. Stato ridotto: v = y1 - y2 per regione."""
    model = "jr"

    def _residual(self, v, G, drive):
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        y0 = A / a * S(v)
        inp = G * (self.Cn @ S(v))
        return v - A / a * (drive + inp + 0.8 * C * S(C * y0)) + B / b * 0.25 * C * S(0.25 * C * y0)

    def _jacobian(self, v, G, drive):
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        y0, d = A / a * S(v), dS(v)
        dy0 = A / a * d
        diag = 1.0 - A / a * 0.8 * C * C * dS(C * y0) * dy0 + B / b * (0.25 * C) ** 2 * dS(0.25 * C * y0) * dy0
        return torch.diag(diag) - A / a * G * self.Cn * d[None, :]

    def _node_state(self, v, G, drive):
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        y0 = A / a * S(v)
        y = np.zeros((self.n, 6))
        y[:, 0] = y0.cpu().numpy()
        y[:, 1] = (A / a * (drive + G * (self.Cn @ S(v)) + 0.8 * C * S(C * y0))).cpu().numpy()
        y[:, 2] = (B / b * 0.25 * C * S(0.25 * C * y0)).cpu().numpy()
        return y

    def _reduced_state(self, y):
        return y[:, 1] - y[:, 2]

    def _linear(self, v, G, drive, s, k, sigma):
        A, B, a, b, C = NODE.A, NODE.B, NODE.a, NODE.b, NODE.C
        y0 = A / a * S(v)
        eta = A * a / (s + a) ** 2
        alpha = eta * dS(v)
        gam = eta * 0.8 * C * C * dS(C * y0)
        beta = B * b * (0.25 * C) ** 2 * dS(0.25 * C * y0) / (s + b) ** 2
        h = eta / (1.0 - alpha * (gam - beta))
        eye = torch.eye(self.n, dtype=torch.complex128, device=self.device)
        return eye - h[:, :, None] * (G * self.K) * dS(v)[None, None, :], h * (sigma / k)[None]


def _wc_sig(x, a, th):
    return torch.sigmoid(a * (x - th)) - 1.0 / (1.0 + math.exp(a * th))


def _wc_slope(x, a, th):
    q = torch.sigmoid(a * (x - th))
    return a * q * (1.0 - q)


class RegionalWC(_Regional):
    """Wilson-Cowan, EEG = E. Stato ridotto: (E di tutte le regioni, I di tutte le regioni)."""
    model = "wc"

    def _inputs(self, state, G, drive):
        E, I = state[: self.n], state[self.n:]
        xe = WC.c_ee * E - WC.c_ei * I + drive + G * (self.Cn @ E)
        xi = WC.c_ie * E - WC.c_ii * I + WC.Q
        return E, I, xe, xi

    def _residual(self, state, G, drive):
        E, I, xe, xi = self._inputs(state, G, drive)
        return torch.cat([E - _wc_sig(xe, WC.a_e, WC.th_e), I - _wc_sig(xi, WC.a_i, WC.th_i)])

    def _jacobian(self, state, G, drive):
        _, _, xe, xi = self._inputs(state, G, drive)
        fe, fi = _wc_slope(xe, WC.a_e, WC.th_e), _wc_slope(xi, WC.a_i, WC.th_i)
        eye = torch.eye(self.n, dtype=torch.float64, device=self.device)
        top = torch.cat([eye - torch.diag(fe * WC.c_ee) - fe[:, None] * G * self.Cn, torch.diag(fe * WC.c_ei)], dim=1)
        bottom = torch.cat([-torch.diag(fi * WC.c_ie), eye + torch.diag(fi * WC.c_ii)], dim=1)
        return torch.cat([top, bottom], dim=0)

    def _node_state(self, state, G, drive):
        return np.stack([state[: self.n].cpu().numpy(), state[self.n:].cpu().numpy()], axis=1)

    def _reduced_state(self, y):
        return np.concatenate([y[:, 0], y[:, 1]])

    def _linear(self, state, G, drive, s, k, sigma):
        _, _, xe, xi = self._inputs(state, G, drive)
        fe, fi = _wc_slope(xe, WC.a_e, WC.th_e), _wc_slope(xi, WC.a_i, WC.th_i)
        D = WC.tau_e * s + 1.0 - fe * WC.c_ee + fe * WC.c_ei * fi * WC.c_ie / (WC.tau_i * s + 1.0 + fi * WC.c_ii)
        h = fe / D
        eye = torch.eye(self.n, dtype=torch.complex128, device=self.device)
        return eye - h[:, :, None] * (G * self.K), WC.tau_e * sigma[None] / (k[None] * D)


MODELS = dict(jr=RegionalJR, wc=RegionalWC)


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


def subject_split(data, seed: int = 69):
    """Meta' dei SOGGETTI per il fit, l'altra meta' per la verifica (stessa divisione per JR e WC, sempre uguale).
    Per ogni meta': (log-spettro medio, |coerenza immaginaria| media, numero di epoche dei soggetti)."""
    A, B = split_half_subjects(len(data["n_epochs"]), 1, seed)[0]
    lp, ic, ne = data["log_psd"], data["imcoh_full"], data["n_epochs"]
    return tuple((lp[i].mean(0), ic[i].mean(0).astype(float), ne[i]) for i in (A, B))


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


def explore(model: _Regional, target_log, target_ic, weights, train, n_points=512, n_zones=5, seed=69, progress=None):
    """Punti di partenza su TUTTO l'intervallo (limiti larghi di `fitting.wide_bounds`), con parametri uguali ovunque.
    Si prova una griglia sparsa di (G, spinta, scala temporale), per ogni punto si aggiustano guadagno e fondo, poi si
    tiene il migliore stabile di ogni fascia di scala temporale (da lento a veloce). Stessa procedura per JR e WC."""
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=model.device)
    target_log, target_ic, weights = t(target_log), t(target_ic), t(weights / np.sum(weights))
    pairs = torch.as_tensor(pair_masks(model.n_ch, train)[0], device=model.device)
    tr = torch.as_tensor(train, device=model.device)
    b = wide_bounds(model.model)
    ts_lo, ts_hi = b["time_scale"]
    U = qmc.Sobol(3, seed=seed, scramble=True).random(n_points)
    Gs = b["G"][1] * 10.0 ** (-4.0 * (1.0 - U[:, 0]))                  # da 1/10000 del tetto al tetto, in scala log
    drives = b["drive"][1] * (0.02 + 0.98 * U[:, 1])
    scales = ts_lo * (ts_hi / ts_lo) ** U[:, 2]
    found, ones = [], torch.ones(model.n, dtype=torch.float64, device=model.device)
    for i, (G, drive, ts) in enumerate(zip(Gs, drives, scales)):
        if progress:
            progress((i + 1) / n_points)
        try:
            model.init_fixed_point(float(G), float(drive), float(ts))
            with torch.no_grad():
                Sx = model.cross_spectrum(t(G), drive * ones, ts * ones, ones)
        except RuntimeError:
            continue
        power = torch.diagonal(Sx, dim1=1, dim2=2).real.mean(1).clamp_min(1e-300)
        g0 = float((weights * (target_log.mean(1) - torch.log(power))).sum())

        def score(x):
            with torch.no_grad():
                lp, ic = model.observe(Sx, t(x[0]), t(x[1]))
                spec, sync = errors(lp, ic, target_log, target_ic, weights, tr, pairs)
            value = float(spec / SCALE[0] + sync / SCALE[1])
            return value if math.isfinite(value) else 1e12

        x0 = np.array([g0, float(target_log[-1].mean()) - 1.0])
        res = minimize(score, x0, method="Nelder-Mead", options=dict(maxiter=60, xatol=1e-2, fatol=1e-3,
                       initial_simplex=[x0, x0 + [1.0, 0.0], x0 + [0.0, 1.0]]))
        found.append(dict(score=float(res.fun), G=float(G), drive=float(drive), time_scale=float(ts),
                          gain=float(math.exp(res.x[0] / 2)), floor=float(math.exp(res.x[1]))))
    edges = ts_lo * (ts_hi / ts_lo) ** (np.arange(n_zones + 1) / n_zones)
    starts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        for c in sorted((c for c in found if lo <= c["time_scale"] <= hi), key=lambda c: c["score"]):
            try:
                model.init_fixed_point(c["G"], c["drive"], c["time_scale"])
            except RuntimeError:
                continue
            if model.stable(c["G"], c["drive"] * np.ones(model.n), c["time_scale"] * np.ones(model.n)):
                starts.append(dict(c, zona=[float(lo), float(hi)]))
                break
    return starts


def fit(model: RegionalJR, params: Params, target_log, target_ic, weights, train, n_iter=600, lr=0.02,
        w_sync=1.0, lam=0.05, check_every=10, callback=None, w_spec=1.0):
    """Adam. Ogni `check_every` passi controlla la stabilita': se persa torna all'ultimo punto stabile e dimezza il passo.
    I due errori sono divisi per le costanti `SCALE`, uguali per WC e JR. `w_spec`/`w_sync` = 0 spengono un errore
    (fit del solo spettro o della sola mappa di sincronia)."""
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=model.device)
    target_log, target_ic, weights = t(target_log), t(target_ic), t(weights / np.sum(weights))
    pairs = torch.as_tensor(pair_masks(model.n_ch, train)[0], device=model.device)
    train = torch.as_tensor(train, device=model.device)
    opt = torch.optim.Adam(params.tensors(), lr=lr)

    def is_stable():
        with torch.no_grad():
            G, drive, ts, _ = params.physical()
            try:
                model.fixed_point(G, drive)
            except RuntimeError:                  # nessun equilibrio: come instabile
                return False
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
    good, scale, history, reverts = snapshot(), SCALE, [], 0
    last, it, tries = good, 0, 0              # last = ultimo passo calcolabile; good = ultimo punto verificato stabile
    while it < n_iter and tries < 2 * n_iter:
        tries += 1
        before = snapshot()
        try:
            G, drive, ts, sigma = params.physical()
            lp, ic = model.observe(model.cross_spectrum(G, drive, ts, sigma), params.log_gain2, params.log_floor)
            spec, sync = errors(lp, ic, target_log, target_ic, weights, train, pairs)
            loss = w_spec * spec / scale[0] + w_sync * sync / scale[1] + lam * params.penalty()
            opt.zero_grad()
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in params.tensors()):
                raise RuntimeError("gradiente non finito")
            torch.nn.utils.clip_grad_norm_(params.tensors(), 10.0)
            last = before
            opt.step()
            failed = None
        except RuntimeError as e:             # il passo precedente ha portato dove non si calcola: si torna li' prima
            failed, back = str(e), last
        if failed is None and (it + 1) % check_every == 0 and not is_stable():
            failed, back = "instabile", good
        if failed is not None:
            restore(back)
            last = good
            reverts += 1
            for g in opt.param_groups:
                g["lr"] *= 0.6
            opt.state.clear()
            if reverts > 40:
                warnings.warn(f"fit fermato al passo {it}: troppi ritorni indietro (ultimo motivo: {failed})")
                break
            continue
        it += 1
        history.append((float(loss.detach()), float(spec.detach()), float(sync.detach())))
        for g in opt.param_groups:            # dopo un ritorno indietro il passo ricresce piano
            g["lr"] = min(lr, g["lr"] * 1.02)
        if it % check_every == 0:
            good = snapshot()
        if callback:
            callback(it, n_iter, history[-1], reverts)
    if not is_stable():
        restore(good)
    return dict(history=np.array(history), reverts=reverts, scale=scale)
