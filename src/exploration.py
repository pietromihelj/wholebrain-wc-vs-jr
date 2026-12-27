"""Lettura della soluzione e esplorazione "allontanandosi dal minimo" (scelta di Pietro, 2026-12-26).

Idea: si trova il minimo (con limiti larghi), poi ci si sposta passo passo in ogni parametro, nei due versi, finche' lo
STATO del modello cambia; quel valore e' il limite da riportare. Non sono intervalli di confidenza: sono i confini
del regime in cui il minimo sta.

Stato = (regime, banda del picco): regime = punto fisso molto smorzato / risonanza rumorosa (vicino a Hopf) / instabile;
banda del picco = delta, theta, alfa o beta, dalla PSD media dei canali. Un cambio di stato e' quindi: la rete
diventa instabile (oltre Hopf: la formula lineare non vale piu'), oppure cambia il regime, oppure il picco passa da
una banda all'altra.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import diagnostics as dg
from .fitting import FitResult, FitSpec, loss_theta, parallel_map, predict_psd_dyn, spec_bounds
from .progress import P

TAU_NODE_MS = 10.0          # costante temporale di riferimento a time_scale = 1 (WC: tau_E = 10 ms; JR: 1/a = 10 ms)
BAND_NAMES = (("delta", 2.0, 4.0), ("theta", 4.0, 8.0), ("alfa", 8.0, 13.0), ("beta", 13.0, 30.0))


def band_of(freq_hz: float) -> str:
    for name, lo, hi in BAND_NAMES:
        if lo <= freq_hz < hi:
            return name
    return "oltre 30 Hz" if freq_hz >= 30.0 else "sotto 2 Hz"


def describe_solution(spec: FitSpec, theta: dict) -> dict:
    """Traduce i parametri in grandezze leggibili (per giudicare se la soluzione e' sensata biologicamente):
    - tau_eff_ms: costante temporale effettiva del nodo (10 ms / time_scale);
    - peak_hz e banda del picco della PSD media sui canali (2-30 Hz);
    - regime e smorzamento relativo (vicino a 0 = vicino a Hopf);
    - input_medio_di_rete: quanto l'accoppiamento alza il drive medio; drive_effettivo = drive + input medio
      (e' il drive che il nodo "sente");
    - stato: (regime, banda del picco), la chiave usata per dire che lo stato e' cambiato."""
    G, drive, ts = theta["G"], theta["drive"], theta["time_scale"]
    p, net = predict_psd_dyn(spec, G, drive, ts, theta.get("gamma", 0.0))
    if p is None:
        return dict(stable=False, stato=("instabile", "-"), regime="instabile (oltre Hopf o senza punto fisso)")
    y, _ = net.fixed_point()
    inp = G * (net.Cn @ net.node.coupling_output(y))
    reg = dg.classify_regime(net, spec.freqs)
    peak = float(spec.freqs[np.argmax(p.mean(axis=1))])
    return dict(stable=True, tau_eff_ms=TAU_NODE_MS / float(np.mean(ts)), peak_hz=peak, peak_band=band_of(peak),
                regime=reg.label, damping=reg.zero_delay_damping, input_medio_di_rete=float(inp.mean()),
                drive_effettivo=float(drive + inp.mean()), stato=(reg.label.split(" (")[0], band_of(peak)))


def _explore_one(args):
    """Una direzione di allontanamento da un parametro (funzione di modulo: serializzabile per i processi)."""
    spec, target, theta0, name, direction, factor, max_steps, refit_iter = args
    keys = ["G", "drive", "time_scale"] + (["gamma"] if spec.fit_gamma else [])
    idx = keys.index(name)
    bnds = spec_bounds(spec)
    lo, hi = bnds[idx]
    x = np.array([theta0[k] for k in keys], float)
    base_state = describe_solution(spec, theta0)["stato"]
    rows = [dict(param=name, value=float(x[idx]), loss=float(loss_theta(x, spec, target)), changed=False,
                 state=base_state, **dict(zip(keys, x.tolist())))]
    start_abs = 0.02 * (hi - lo)                       # passo assoluto se il parametro parte da (quasi) zero
    limit = None
    for step in range(1, max_steps + 1):
        v_old = x[idx]
        if name == "gamma" or abs(v_old) < 1e-6 * max(abs(hi), 1.0):
            v_new = v_old + direction * start_abs * (factor ** step - 1.0 + 0.1)
        else:
            v_new = v_old * (factor if direction > 0 else 1.0 / factor)
        if not (lo <= v_new <= hi):
            limit = dict(kind="limite del parametro", value=float(np.clip(v_new, lo, hi)), last_same_state=float(v_old))
            break
        x[idx] = v_new
        others = [i for i in range(len(keys)) if i != idx]
        if refit_iter > 0 and others:
            def f(z, x=x.copy()):
                xx = x.copy()
                xx[others] = z
                return loss_theta(xx, spec, target)
            r = minimize(f, x[others], method="Nelder-Mead", bounds=[bnds[i] for i in others],
                         options=dict(maxiter=refit_iter, xatol=1e-5, fatol=1e-9, adaptive=True))
            x[others] = r.x
        th = dict(zip(keys, x.tolist()))
        th.setdefault("gamma", 0.0)
        d = describe_solution(spec, th)
        changed = d["stato"] != base_state
        rows.append(dict(param=name, value=float(x[idx]), loss=float(loss_theta(x, spec, target)), changed=changed,
                         state=d["stato"], peak_hz=d.get("peak_hz", np.nan), damping=d.get("damping", np.nan),
                         **dict(zip(keys, x.tolist()))))
        if changed:
            limit = dict(kind="cambio di stato", value=float(v_new), last_same_state=float(v_old),
                         da=base_state, a=d["stato"])
            break
    return dict(param=name, direction=direction, rows=rows, limit=limit)


def explore_from_minimum(spec: FitSpec, target: np.ndarray, fit: FitResult, factor: float = 1.15, max_steps: int = 40,
                         refit_iter: int = 60, workers: int = 1) -> dict:
    """Parte dal minimo e se ne allontana passo passo in ogni parametro (G, drive, time_scale[, gamma]), nei due versi.
    A ogni passo il parametro e' moltiplicato per `factor` (o diviso); gli altri sono riottimizzati un poco (Nelder-Mead,
    `refit_iter` valutazioni, partenza dal passo precedente) cosi' la loss segue la valle. Si ferma al cambio di stato o al
    limite del parametro. Ritorna {param: {+1: {...}, -1: {...}}} con le righe e il limite
    (`limit['value']` = primo valore con stato diverso, `limit['last_same_state']` = ultimo valore ancora nello stato del minimo)."""
    keys = ["G", "drive", "time_scale"] + (["gamma"] if spec.fit_gamma else [])
    jobs = [(spec, target, fit.theta, k, dr, factor, max_steps, refit_iter) for k in keys for dr in (+1, -1)]
    out = parallel_map(_explore_one, jobs, workers, on_done=lambda i, n: P.frac(i / n))
    res: dict = {}
    for o in out:
        res.setdefault(o["param"], {})[o["direction"]] = o
    return res


def limits_table(explored: dict) -> list[dict]:
    """Tabella piatta dei limiti: una riga per parametro e verso."""
    rows = []
    for name, d in explored.items():
        for direction, o in d.items():
            lim = o["limit"]
            rows.append(dict(parametro=name, verso="aumenta" if direction > 0 else "diminuisce",
                             tipo=lim["kind"] if lim else "nessun cambio entro i passi",
                             ultimo_valore_stesso_stato=lim["last_same_state"] if lim else np.nan,
                             primo_valore_stato_diverso=lim["value"] if lim else np.nan,
                             da=lim.get("da") if lim else None, a=lim.get("a") if lim else None))
    return rows
