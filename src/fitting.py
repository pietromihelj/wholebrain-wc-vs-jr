"""Fit del modello whole-brain lineare sul log-spettro EEG per canale (brief sez. 7, 9).

Parametri:
  DINAMICI (3, ottimizzazione esterna):  G, drive, time_scale    [+ gamma se si fitta il gradiente, Milestone 7]
  OSSERVAZIONE (2, ciclo interno):       guadagno g, fondo piatto floor  (observation.fit_gain_floor)
Loss = errore quadratico medio pesato sul log-spettro (canali x frequenze), pesi `features.fit_weights`.
Se la rete e' instabile (criterio di Nyquist con ritardi, diagnostics) la loss e' una penalita' grande e liscia:
il fit lineare non puo' scegliere il ciclo limite (brief sez. 10), lo si dichiara con il regime riportato.

Il target e' sempre una matrice (n_f, n_canali) di log-PSD sulla griglia `freqs` della specifica: puo' venire da
LEMON (media di gruppo), da un EEG sintetico (parameter/model recovery) o da una simulazione non lineare.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import differential_evolution, minimize

from . import diagnostics as dg
from . import features, observation
from .anatomy import normalize_connectome
from .linear_spectra import regional_cross_spectrum, transfer_matrix
from .network import Network, gradient_time_scale
from .synthetic import Anatomy
from .progress import P

PENALTY = 1e3


@dataclass
class FitSpec:
    """Tutto cio' che definisce UN fit, esplicito (nessun parametro nascosto)."""
    model: str                                   # "wc" | "jr"
    anatomy: Anatomy
    v: float = 5.0                               # m/s (deciso 2026-12-24)
    normalization: str = "mean_strength"         # deciso 2026-12-24
    freqs: np.ndarray = field(default_factory=lambda: np.arange(2.0, 30.01, 1.0))
    weight_scheme: str = "log_freq"              # DECISO da Pietro (2026-12-26): w ~ 1/f
    bounds: dict = field(default_factory=dict)   # override: {"G": (lo, hi), "drive": (lo, hi), "time_scale": (lo, hi)}
    bounds_preset: str = "wide"                  # "wide" (default, scelta di Pietro) | "proposed" (dai regimi del nodo singolo)
    with_floor: bool = True
    node_kw: dict = field(default_factory=dict)
    fit_gamma: bool = False                      # Milestone 7: gradiente su time_scale
    gamma_bounds: tuple = (-0.5, 0.5)
    sigma: float = 1.0                           # rumore dinamico fisso a 1 (g lo assorbe)
    connectome: np.ndarray | None = None         # connettoma ALTERNATIVO (null): se None usa anatomy.C
    delays_D: np.ndarray | None = None           # distanze ALTERNATIVE (null ritardi): se None usa anatomy.D
    delay_scale: float = 1.0
    window_s: float | None = None                # finestra di Hann dei dati (s); None = spettro esatto

    def __post_init__(self):
        C = self.anatomy.C if self.connectome is None else self.connectome
        self.Cn, self.norm_scale = normalize_connectome(C, self.normalization)
        self.D = self.anatomy.D if self.delays_D is None else self.delays_D
        self.weights = features.fit_weights(self.freqs, self.weight_scheme)
        if self.fit_gamma and self.anatomy.h is None:
            raise ValueError("fit_gamma richiede il gradiente anatomy.h")

    @property
    def n_ch(self) -> int:
        return self.anatomy.L.shape[0]

    def make_network(self, G: float, drive: float, time_scale: float, gamma: float = 0.0) -> Network:
        ts = gradient_time_scale(time_scale, gamma, self.anatomy.h) if (self.fit_gamma or gamma != 0.0) else time_scale
        return Network(model=self.model, Cn=self.Cn, D=self.D, v=self.v, G=G, drive=drive, time_scale=ts,
                       sigma=self.sigma, node_kw=self.node_kw, delay_scale=self.delay_scale)


def wide_bounds(model: str) -> dict:
    """Limiti LARGHI: solo positivita' e un tetto lontano (scelta di Pietro, 2026-12-26: prima si fitta quasi senza limiti,
    poi si guarda se la soluzione e' biologicamente sensata). Il vincolo di stabilita' resta (la formula lineare non vale
    oltre Hopf). Non e' "nessun limite": DE ha bisogno di un intervallo finito."""
    if model == "wc":
        return {"G": (0.0, 20.0), "drive": (0.0, 12.0), "time_scale": (0.02, 5.0)}
    if model == "jr":
        return {"G": (0.0, 2000.0), "drive": (0.0, 1000.0), "time_scale": (0.1, 4.0)}
    raise ValueError(model)


def default_bounds(model: str) -> dict:
    """PROPOSTE di limiti (NON decisi da Pietro). Derivate dai regimi del nodo singolo (memory/teorica.md):
    WC: drive P in (1.3, 4.9) = fuoco stabile prima di Hopf (4.97); time_scale 0.1-2 copre "lento" (0.14-0.43) e
    "veloce" (~1). JR: p in (320, 700) = fuoco stabile sopra la Hopf superiore (315.7); time_scale 0.5-1.5.
    G: intervallo largo, le soluzioni instabili vengono penalizzate (il bordo reale lo trova il fit)."""
    if model == "wc":
        return {"G": (0.0, 1.0), "drive": (1.3, 4.9), "time_scale": (0.1, 2.0)}
    if model == "jr":
        return {"G": (0.0, 200.0), "drive": (320.0, 700.0), "time_scale": (0.5, 1.5)}
    raise ValueError(model)


def predict_psd_dyn(spec: FitSpec, G: float, drive: float, time_scale: float, gamma: float = 0.0):
    """PSD ai sensori con g=1 e fondo=0 (parte dinamica pura) (n_f, n_ch) e il regime. None se instabile."""
    net = spec.make_network(G, drive, time_scale, gamma)
    try:
        y, iso_ok = net.fixed_point()
    except RuntimeError:
        return None, None
    if not iso_ok:
        return None, None
    try:
        nz = dg.nyquist_unstable_count(net, y)
    except RuntimeError:                      # parametri estremi: criterio non applicabile -> trattati come non validi
        return None, None
    if nz != 0:
        return None, None
    L = spec.anatomy.L

    def sensor(f):                                          # diag di L S_x L^T = 2 sum_j |(L Hx)_cj|^2
        return 2.0 * (np.abs(L @ transfer_matrix(net, f, y)) ** 2).sum(axis=2)

    p = sensor(spec.freqs) if spec.window_s is None else features.windowed_spectrum(sensor, spec.freqs, spec.window_s)
    if not np.all(np.isfinite(p)) or (p <= 0).any():
        return None, None
    return p, net


def _unpack(spec: FitSpec, theta):
    G, drive, ts = theta[:3]
    gamma = theta[3] if spec.fit_gamma else 0.0
    return float(G), float(drive), float(ts), float(gamma)


def loss_theta(theta, spec: FitSpec, target_log: np.ndarray) -> float:
    """Loss esterna: lancia il ciclo interno (g, floor). Penalita' liscia se instabile."""
    G, drive, ts, gamma = _unpack(spec, theta)
    p, _ = predict_psd_dyn(spec, G, drive, ts, gamma)
    if p is None:
        return PENALTY
    inner = observation.fit_gain_floor(p, target_log, spec.weights, spec.n_ch, spec.with_floor)
    return float(inner["loss"])


@dataclass
class FitResult:
    theta: dict
    loss: float
    gain: float
    floor: float
    floor_share: float
    regime: object
    model_log_psd: np.ndarray
    n_eval: int
    stuck_at_penalty: bool


SCAN_SHARE, DE_END = 0.25, 0.45        # quote della barra di un fit: scansione, evoluzione, rifinitura


def spec_bounds(spec: FitSpec) -> list:
    """Lista dei limiti [G, drive, time_scale(, gamma)] secondo `bounds_preset` ed eventuali override in `spec.bounds`."""
    base = wide_bounds(spec.model) if spec.bounds_preset == "wide" else default_bounds(spec.model)
    b = {**base, **spec.bounds}
    return [b["G"], b["drive"], b["time_scale"]] + ([spec.gamma_bounds] if spec.fit_gamma else [])


class _Loss:
    """Loss come oggetto richiamabile SERIALIZZABILE (serve a `differential_evolution(workers=...)` su Windows,
    dove i processi figli ricevono la funzione via pickle: una funzione locale non si puo' serializzare)."""

    def __init__(self, spec: FitSpec, target_log: np.ndarray):
        self.spec, self.target = spec, target_log

    def __call__(self, th):
        return loss_theta(th, self.spec, self.target)


def fit_group(spec: FitSpec, target_log: np.ndarray, seed: int = 69, maxiter: int = 40, popsize: int = 10,
              polish: bool = True, x0: np.ndarray | None = None, workers: int = 1, n_init_samples: int = 0,
              scan_time_scale: int = 0) -> FitResult:
    """Fit globale (differential evolution, derivate non necessarie: la loss ha scalini di stabilita') + rifinitura locale.
    Con `x0` aggiunge un punto di partenza alla popolazione iniziale (utile nei test di recovery).
    `workers` > 1 (o -1 = tutti i core) valuta la popolazione in parallelo (aggiornamento "deferred": la traiettoria
    dell'ottimizzazione e' diversa da quella seriale, il minimo cercato e' lo stesso). Chiamare da `if __name__ == "__main__"`.
    `n_init_samples` > 0: con limiti larghi quasi tutto lo spazio e' instabile (loss = penalita' piatta, la DE non ha
    gradiente da seguire); si campionano `n_init_samples` punti (Sobol) nel box, si valutano (in parallelo) e la popolazione
    iniziale e' fatta dei migliori. Consigliato (es. 300) con `bounds_preset="wide"`.
    `scan_time_scale` > 0: scansione della scala temporale su `scan_time_scale` valori log-spaziati; per ciascuno si ottimizzano
    G e drive (2D, budget piccolo, in parallelo) e i migliori diventano la popolazione iniziale. La scala temporale e' il
    parametro che sposta la frequenza di risonanza: scandirla evita le valli profonde ma sbagliate (osservato: WC con limiti
    larghi si bloccava a time_scale ~3 con loss 3, lontano dalla soluzione vera)."""
    bounds = spec_bounds(spec)
    f = _Loss(spec, target_log)

    init = "sobol"
    lo, hi = np.array(bounds).T
    n_pop = popsize * len(bounds)
    if n_init_samples > 0:
        from scipy.stats import qmc
        U = qmc.Sobol(len(bounds), seed=seed, scramble=True).random(n_init_samples)
        X = lo + (hi - lo) * U
        log_dim = (lo > 0) & (hi / np.where(lo > 0, lo, 1) > 20)             # dimensioni a scala larga (time_scale): log-uniformi
        X[:, log_dim] = np.exp(np.log(lo[log_dim]) + (np.log(hi[log_dim]) - np.log(lo[log_dim])) * U[:, log_dim])
        vals = np.array(parallel_map(f, list(X), workers))
        order = np.argsort(vals)
        # rifinitura locale dei migliori candidati (la DE da sola resta intrappolata in valli profonde ma sbagliate)
        n_top = min(8, int((vals < PENALTY).sum()))
        if n_top > 0:
            top = [(f, X[i], bounds) for i in order[:n_top]]
            for i, (xx, ff) in zip(order[:n_top], parallel_map(_polish_one, top, workers)):
                X[i], vals[i] = xx, ff
            order = np.argsort(vals)
        pop = X[order[:n_pop]]
        if pop.shape[0] < n_pop:
            pop = np.vstack([pop, lo + (hi - lo) * np.random.default_rng(seed).random((n_pop - pop.shape[0], len(bounds)))])
        if x0 is not None:
            pop[0] = np.clip(x0, lo, hi)
        init = pop
    elif scan_time_scale > 0:
        ks = np.exp(np.linspace(np.log(lo[2]), np.log(hi[2]), scan_time_scale))
        jobs = [(spec, target_log, float(k), seed + i, bounds) for i, k in enumerate(ks)]
        res_k = parallel_map(_fit_fixed_k, jobs, workers, on_done=lambda i, n: P.frac(SCAN_SHARE * i / n))
        res_k = sorted(res_k, key=lambda t: t[1])
        pop = np.array([r[0] for r in res_k])
        rng = np.random.default_rng(seed)
        if pop.shape[0] < n_pop:
            pop = np.vstack([pop, lo + (hi - lo) * rng.random((n_pop - pop.shape[0], len(bounds)))])
        pop = pop[:n_pop]
        if x0 is not None:
            pop[-1] = np.clip(x0, lo, hi)
        init = pop
    elif x0 is not None:
        rng = np.random.default_rng(seed)
        pop = lo + (hi - lo) * rng.random((n_pop, len(bounds)))
        pop[0] = np.clip(x0, lo, hi)
        init = pop
    par = workers not in (0, 1)
    start = SCAN_SHARE if scan_time_scale > 0 else 0.0
    generation, polish_iter = [0], [0]

    def on_generation(intermediate_result):                   # solo lettura: non cambia l'ottimizzazione
        generation[0] += 1
        P.frac(start + (DE_END - start) * generation[0] / maxiter, float(intermediate_result.fun))

    def on_polish(intermediate_result):
        polish_iter[0] += 1
        P.frac(DE_END + (0.98 - DE_END) * (1 - np.exp(-polish_iter[0] / 250)), float(intermediate_result.fun))

    res = differential_evolution(f, bounds, callback=on_generation, seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-8, polish=False,
                                 init=init, updating="deferred" if par else "immediate", workers=workers if par else 1)
    x, fx = res.x, res.fun
    if polish and fx < PENALTY:
        for _ in range(3):                                   # riavvii: Nelder-Mead si ferma facilmente su valli strette
            loc = minimize(f, x, method="Nelder-Mead", bounds=bounds, callback=on_polish,
                           options=dict(xatol=1e-7, fatol=1e-12, maxiter=800, adaptive=True))
            if loc.fun < fx - 1e-12:
                x, fx = loc.x, loc.fun
            else:
                break
    G, drive, ts, gamma = _unpack(spec, x)
    p, net = predict_psd_dyn(spec, G, drive, ts, gamma)
    if p is None:
        return FitResult(dict(G=G, drive=drive, time_scale=ts, gamma=gamma), float(fx), np.nan, np.nan, np.nan,
                         None, np.full_like(target_log, np.nan), res.nfev, True)
    inner = observation.fit_gain_floor(p, target_log, spec.weights, spec.n_ch, spec.with_floor)
    model_log = np.log(inner["gain"] ** 2 * p + inner["floor"] * (1 - 1 / spec.n_ch))
    return FitResult(dict(G=G, drive=drive, time_scale=ts, gamma=gamma), float(inner["loss"]), inner["gain"],
                     inner["floor"], inner["floor_share"], dg.classify_regime(net, spec.freqs), model_log,
                     res.nfev, False)


# ----------------------------------------------------------------------------------------------
# dati sintetici, recovery, split-half
# ----------------------------------------------------------------------------------------------
def synthetic_target(spec: FitSpec, theta: dict, gain: float, floor: float, n_segments: int | None = None,
                     seed: int = 69) -> np.ndarray:
    """Log-spettro "dati" generato dal modello con parametri noti. Se `n_segments` e' dato, aggiunge il rumore di
    stima di una PSD media su n segmenti: log(chi2_{2K}/(2K)), sd ~ 1/sqrt(K) (per bin; indipendente tra canali)."""
    p, net = predict_psd_dyn(spec, theta["G"], theta["drive"], theta["time_scale"], theta.get("gamma", 0.0))
    if p is None:
        raise ValueError("i parametri veri danno una rete instabile")
    lg = np.log(gain ** 2 * p + floor * (1 - 1 / spec.n_ch))
    if n_segments:
        rng = np.random.default_rng(seed)
        K = n_segments
        lg = lg + np.log(rng.chisquare(2 * K, size=lg.shape) / (2 * K))
    return lg


def parameter_recovery(spec: FitSpec, truths: list[dict], gain: float = 1.0, floor: float = 0.0,
                       n_segments: int | None = 200, seed: int = 69, **fit_kw) -> list[dict]:
    """Per ogni parametro vero: genera dati, fitta con la stessa pipeline, confronta (brief sez. 9)."""
    rows = []
    for i, th in enumerate(truths):
        tgt = synthetic_target(spec, th, gain, floor, n_segments, seed + i)
        r = fit_group(spec, tgt, seed=seed + i, **fit_kw)
        rows.append(dict(true_G=th["G"], est_G=r.theta["G"], true_drive=th["drive"], est_drive=r.theta["drive"],
                         true_ts=th["time_scale"], est_ts=r.theta["time_scale"], loss=r.loss, gain=r.gain,
                         floor_share=r.floor_share, stuck=r.stuck_at_penalty))
    return rows


def model_recovery(anatomy: Anatomy, truth: dict, true_model: str, fit_models=("wc", "jr"), gain: float = 1.0,
                   floor: float = 0.0, n_segments: int | None = 200, seed: int = 69, spec_kw: dict | None = None,
                   **fit_kw) -> dict:
    """Genera dati da `true_model` (parametri `truth`) e li fitta con ogni modello in `fit_models`: se il modello
    vero non ha loss minore, i due nodi non sono distinguibili con queste feature (brief sez. 9)."""
    spec_kw = spec_kw or {}
    gen = FitSpec(model=true_model, anatomy=anatomy, **spec_kw)
    tgt = synthetic_target(gen, truth, gain, floor, n_segments, seed)
    out = {}
    for m in fit_models:
        sp = FitSpec(model=m, anatomy=anatomy, **spec_kw)
        out[m] = fit_group(sp, tgt, seed=seed, **fit_kw)
    return out


def split_half_subjects(n_subjects: int, n_rep: int, seed: int = 69) -> list[tuple[np.ndarray, np.ndarray]]:
    """Coppie (A, B) di indici di soggetti: n_rep divisioni casuali in due meta' (stesso seed -> stesse divisioni)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        perm = rng.permutation(n_subjects)
        h = n_subjects // 2
        out.append((np.sort(perm[:h]), np.sort(perm[h:2 * h])))
    return out


def split_half_ceiling(subject_log_psd: np.ndarray, weights: np.ndarray, n_rep: int = 50, seed: int = 69) -> dict:
    """Tetto/noise floor split-half dello spettro: errore pesato (stessa loss del fit) tra la media di gruppo della meta' A
    e quella della meta' B. Nessun modello puo' fare meglio di questo ordine di grandezza su dati di gruppo.
    subject_log_psd: (n_soggetti, n_f, n_ch)."""
    w = weights / weights.sum()
    losses = []
    for A, B in split_half_subjects(subject_log_psd.shape[0], n_rep, seed):
        d = subject_log_psd[A].mean(0) - subject_log_psd[B].mean(0)
        losses.append(float((w[:, None] * d ** 2).sum() / d.shape[1]))
    return dict(mean=float(np.mean(losses)), sd=float(np.std(losses)), losses=np.array(losses))


def split_half_fit(spec: FitSpec, subject_log_psd: np.ndarray, n_rep: int = 1, seed: int = 69,
                   subject_conn: np.ndarray | None = None, conn_model=None, **fit_kw) -> list[dict]:
    """Fit su meta' A e valutazione su meta' B (stessi parametri, g e floor RIFITTATI su B? NO: tenuti da A).
    Ritorna per ripetizione: loss su A, loss su B (con g e floor di A), loss A-vs-B dei dati (distanza di riferimento)."""
    rows = []
    w = spec.weights
    for r, (A, B) in enumerate(split_half_subjects(subject_log_psd.shape[0], n_rep, seed)):
        tA, tB = subject_log_psd[A].mean(0), subject_log_psd[B].mean(0)
        with P.fit(f"split-half {r + 1} di {n_rep}"):
            fit = fit_group(spec, tA, seed=seed + r, **fit_kw)
        if fit.stuck_at_penalty:
            rows.append(dict(rep=r, loss_A=np.nan, loss_B=np.nan, data_AB=np.nan, stuck=True))
            continue
        lossB = float((w[:, None] * (fit.model_log_psd - tB) ** 2).sum() / tB.shape[1])
        dAB = float((w[:, None] * (tA - tB) ** 2).sum() / tA.shape[1])
        row = dict(rep=r, loss_A=fit.loss, loss_B=lossB, data_AB=dAB, stuck=False, **fit.theta)
        if subject_conn is not None and conn_model is not None:        # connettivita' mai vista dal fit (meta' B)
            cm, cB = conn_model(spec, fit.theta, fit.gain, fit.floor), subject_conn[B].mean(0)
            cA = subject_conn[A].mean(0)
            iu = np.triu_indices_from(cB, 1)
            row["conn_B"] = float(np.corrcoef(cm[iu], cB[iu])[0, 1]) if cm is not None and np.ptp(cm) > 0 else float("nan")
            row["conn_AB"] = float(np.corrcoef(cA[iu], cB[iu])[0, 1])
        rows.append(row)
    return rows


class _LossFixedK:
    """Loss con la scala temporale fissata: variabili (G, drive[, gamma])."""

    def __init__(self, spec, target, k):
        self.spec, self.target, self.k = spec, target, k

    def __call__(self, z):
        th = [z[0], z[1], self.k] + ([z[2]] if self.spec.fit_gamma else [])
        return loss_theta(th, self.spec, self.target)


def _fit_fixed_k(args):
    """Ottimizzazione (G, drive[, gamma]) a time_scale fissato (DE seriale con budget piccolo). Ritorna (theta completo, loss)."""
    spec, target, k, seed, bounds = args
    b = [bounds[0], bounds[1]] + ([bounds[3]] if spec.fit_gamma else [])
    f = _LossFixedK(spec, target, k)
    r = differential_evolution(f, b, seed=seed, maxiter=12, popsize=8, tol=1e-6, polish=False, init="sobol", updating="immediate")
    z = r.x
    theta = [z[0], z[1], k] + ([z[2]] if spec.fit_gamma else [])
    return np.array(theta), float(r.fun)


def _polish_one(args):
    """Nelder-Mead breve da un candidato (serializzabile, per `parallel_map`)."""
    f, x, bounds = args
    r = minimize(f, x, method="Nelder-Mead", bounds=bounds, options=dict(maxiter=200, xatol=1e-6, fatol=1e-10, adaptive=True))
    return (r.x, r.fun) if r.fun < f(x) else (x, f(x))


def parallel_map(fn, items, workers: int = 1, on_done=None):
    """map in parallelo su processi (workers=-1: tutti i core). `fn` deve essere serializzabile (funzione di modulo o oggetto)."""
    def collect(results):
        out = []
        for r in results:
            out.append(r)
            if on_done:
                on_done(len(out), len(items))               # avanzamento: chiamata nel processo principale
        return out

    if workers in (0, 1) or len(items) <= 1:
        return collect(fn(i) for i in items)
    import os
    n = (os.cpu_count() or 1) if workers < 0 else workers
    with ProcessPoolExecutor(max_workers=min(n, len(items))) as ex:
        return collect(ex.map(fn, items, chunksize=max(1, len(items) // (4 * n))))
