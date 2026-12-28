"""Orchestrazione di un'analisi completa: dati (veri o sintetici) -> fit -> connettivita' -> esplorazione dal minimo -> null.

Contiene la logica di `scripts/06_fit_baseline.py` (gli script restano sottili e questo e' testabile).
Un "run" e' una cartella `results/fit/<nome>/grezzi/` con `summary.json` (numeri e tabelle) e `arrays.npz` (matrici);
`scripts/07_make_figures.py` rilegge il run e disegna le figure.
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import connectivity, exploration, features, fitting, lemon, nulls, observation
from .fitting import FitSpec, fit_group
from .simulate import simulate_network
from .synthetic import Anatomy
from .progress import P, fmt_time

ALPHA = (8.0, 13.0)
DEFAULT_TRUTH = {"wc": dict(G=0.05, drive=1.8, time_scale=0.3, sigma_sim=2e-3),
                 "jr": dict(G=5.0, drive=400.0, time_scale=0.9, sigma_sim=0.5)}


# ----------------------------------------------------------------------------------------------
# dati
# ----------------------------------------------------------------------------------------------
def synthetic_recording(anatomy: Anatomy, model: str, truth: dict, freqs: np.ndarray, T: float = 120.0, floor: float = 0.0,
                        seed: int = 69, node_kw: dict | None = None, dt: float = 5e-4) -> dict:
    """"EEG finto" generato dalla simulazione NON lineare (indipendente dalla formula lineare del fit), cosi' il fit lineare
    e' messo alla prova su dati che non ha prodotto lui. Ritorna log-spettro (n_f, n_ch) sulla griglia del fit, connettivita'
    immaginaria in alfa, e le stesse due misure sulle due meta' temporali (per il tetto di rumore).
    Il rumore di osservazione bianco ha densita' unilaterale `floor` (unita' del segnale)."""
    spec = FitSpec(model=model, anatomy=anatomy, freqs=freqs, node_kw=node_kw or {})
    net = spec.make_network(truth["G"], truth["drive"], truth["time_scale"])
    net.sigma = truth["sigma_sim"]
    res = simulate_network(net, T=T, dt=dt, burn=3.0, decim=2, seed=seed)
    fs = res["fs"]
    eeg = anatomy.L @ res["x"]
    if floor > 0:
        rng = np.random.default_rng(seed + 1)
        eeg = eeg + rng.normal(scale=np.sqrt(floor * fs / 2.0), size=eeg.shape)
        eeg = eeg - eeg.mean(axis=0, keepdims=True)                      # riferimento medio
    nper = int(4 * fs)

    def feats(x):
        f, lp = features.log_psd(x, fs, nper, band=(freqs[0], freqs[-1]))
        tgt = np.stack([np.interp(freqs, f, lp[:, c]) for c in range(lp.shape[1])], axis=1)
        fc, S = features.cross_spectrum(x, fs, nper)
        return tgt, connectivity.imag_coherence_band(S, fc, ALPHA)

    tgt, conn = feats(eeg)
    h = eeg.shape[1] // 2
    tA, cA = feats(eeg[:, :h])
    tB, cB = feats(eeg[:, h:])
    w = features.fit_weights(freqs)
    d = tA - tB
    return dict(target_log=tgt, conn_data=conn, fs=fs, truth=truth, window_s=nper / fs,
                spectrum_ceiling_loss=float((w[:, None] * d ** 2).sum() / d.shape[1]),
                conn_ceiling=connectivity.topography_similarity(cA, cB)["pearson"])


def group_from_features(npz_path: str | Path, n_rep: int = 50, seed: int = 69) -> dict:
    """Bersaglio di gruppo da `data/processed/lemon_ec_features.npz` (prodotto da 05_extract_lemon_features.py):
    media di gruppo del log-spettro e della connettivita', e tetti split-half di entrambi."""
    z = np.load(npz_path, allow_pickle=True)
    lp, ic, freqs = z["log_psd"], z["imcoh"], z["freqs"]
    w = features.fit_weights(freqs)
    ceil = fitting.split_half_ceiling(lp, w, n_rep, seed)
    extra = {}
    if "imcoh_full" in z.files:                              # sincronia a tutte le frequenze (verifica, non fittata)
        full = z["imcoh_full"]
        extra = dict(conn_data_freq=full.mean(0),
                     conn_ceiling_freq=[connectivity.split_half_reproducibility(full[:, k], n_rep, seed)["mean"]
                                        for k in range(full.shape[1])])
    return dict(**extra, target_log=lp.mean(0), conn_data=ic.mean(0), freqs=freqs, window_s=lemon.EPOCH_S, ch_names=list(z["ch_names"]),
                subject_log_psd=lp, per_subject_conn=ic, spectrum_ceiling=ceil, spectrum_ceiling_loss=ceil["mean"],
                conn_ceiling=connectivity.split_half_reproducibility(ic, n_rep, seed)["mean"])


# ----------------------------------------------------------------------------------------------
# fit e controlli
# ----------------------------------------------------------------------------------------------
def null_specs(spec: FitSpec, seed: int = 69, n_surrogates: int = 1) -> dict[str, FitSpec]:
    """Le versioni del modello con UN ingrediente tolto/rimescolato (stesso budget di fit, stessa normalizzazione)."""
    an = spec.anatomy
    C = an.C if spec.connectome is None else spec.connectome
    try:
        lam = nulls.estimate_lambda(C, an.D)
    except ValueError:
        lam = float(np.median(an.D[C > 0]))
    density = float((C > 0).sum() / C.size)

    def v(**kw):
        return replace(spec, **kw)

    out = {
        "modello completo": spec,
        "connettoma rimescolato": v(connectome=nulls.shuffled_connectome(C, an.D, seed=seed)),
        "geometrico (stessa scala dei pesi)": v(connectome=nulls.geometric_connectome_matched(C, an.D)),
        "geometrico exp(-d/lambda)": v(connectome=nulls.geometric_connectome(an.D, lam, density=density)),
        "G = 0 (senza connessioni)": v(bounds={**spec.bounds, "G": (0.0, 1e-9)}),
        "ritardi rimescolati": v(delays_D=nulls.shuffled_delays(an.D, seed)),
        "ritardi uniformi": v(delays_D=nulls.uniform_delays(an.D)),
        "nessun ritardo": v(delay_scale=0.0),
    }
    for i in range(1, n_surrogates):                     # repliche dei null casuali ("nome #k")
        out[f"connettoma rimescolato #{i + 1}"] = v(connectome=nulls.shuffled_connectome(C, an.D, seed=seed + i))
        out[f"ritardi rimescolati #{i + 1}"] = v(delays_D=nulls.shuffled_delays(an.D, seed + i))
    return out


def summarise_nulls(rows: list[dict]) -> list[dict]:
    """Una riga per tipo di null: mediana di loss e connettivita' sulle repliche; `p_loss` = p-value empirico
    (quante repliche fittano almeno bene quanto il modello completo, con correzione +1), solo se le repliche sono > 1."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["nome"].split(" #")[0], []).append(r)
    full = rows[0]["loss"] if rows else float("nan")

    def med(g, k):
        v = [r[k] for r in g if r.get(k) == r.get(k) and r.get(k) is not None]
        return float(np.median(v)) if v else float("nan")

    out = []
    for name, g in groups.items():
        row = dict(nome=name, loss=med(g, "loss"), conn_pearson=med(g, "conn_pearson"), repliche=len(g))
        if len(g) > 1:
            losses = np.array([r["loss"] for r in g if r["loss"] == r["loss"]])
            row["p_loss"] = float(nulls.gradient_null_pvalue(full, losses, alternative="less"))
        out.append(row)
    return out


def model_connectivity_of(spec: FitSpec, theta: dict, gain: float, floor: float, band=ALPHA) -> np.ndarray | None:
    net = spec.make_network(theta["G"], theta["drive"], theta["time_scale"], theta.get("gamma", 0.0))
    try:
        net.fixed_point()
    except RuntimeError:
        return None
    return connectivity.model_connectivity(net, spec.anatomy.L, gain, floor, band, window_s=spec.window_s)


def connectivity_by_freq(spec: FitSpec, theta: dict, gain: float, floor: float, data_freq: np.ndarray):
    """(matrici del modello, correlazione coi dati) a ogni frequenza; (None, None) se la rete non ha punto fisso."""
    net = spec.make_network(theta["G"], theta["drive"], theta["time_scale"], theta.get("gamma", 0.0))
    try:
        net.fixed_point()
    except RuntimeError:
        return None, None
    cm = connectivity.model_connectivity_by_freq(net, spec.anatomy.L, gain, floor, spec.freqs, spec.window_s)
    return cm, connectivity.similarity_by_freq(data_freq, cm)


def analyse(spec: FitSpec, data: dict, workers: int = 1, maxiter: int = 40, popsize: int = 10, seed: int = 69, scan: int = 16,
            do_explore: bool = True, do_nulls: bool = True, explore_kw: dict | None = None, verbose: bool = True,
            checkpoint=None, n_surrogates: int = 1, n_split: int = 0, label: str | None = None, status_path=None) -> dict:
    """Fit di gruppo + connettivita' predetta + esplorazione + null. Ritorna dict serializzabile (arrays in `arrays`).
    `checkpoint(result, stage)` e' chiamato dopo OGNI passo (fit, esplorazione, ogni singolo null) con il risultato parziale:
    se il processo viene interrotto non si perde il lavoro gia' fatto (`summary["stage"]` dice a che punto era)."""
    tgt, conn = data["target_log"], data["conn_data"]
    do_split = bool(n_split) and "subject_log_psd" in data
    sps = null_specs(spec, seed, n_surrogates) if do_nulls else {}
    parts = ["fit principale"] + (["limiti del regime"] if do_explore else []) + (["split-half"] if do_split else []) + (
        ["controlli nulli"] if do_nulls else [])

    def part(name):
        P.part(f"parte {parts.index(name) + 1} di {len(parts)}: {name}")

    if verbose and label:                                     # barre di avanzamento (un passo = un fit)
        P.open(label, 1 + do_explore + (n_split if do_split else 0) + max(len(sps) - 1, 0), status_path)
    t0 = time.time()
    part("fit principale")
    with P.fit("fit principale"):
        fit = fit_group(spec, tgt, seed=seed, maxiter=maxiter, popsize=popsize, workers=workers,
                        scan_time_scale=scan if spec.bounds_preset == "wide" else 0)
    out: dict = dict(model=spec.model, observe=spec.node_kw.get("observe", "E" if spec.model == "wc" else "y1-y2"),
                     bounds_preset=spec.bounds_preset, weights=spec.weight_scheme, v=spec.v, n_regions=spec.anatomy.n,
                     n_channels=spec.n_ch, seed=seed, stuck_at_penalty=fit.stuck_at_penalty,
                     spectrum_ceiling_loss=data.get("spectrum_ceiling_loss"), conn_ceiling=data.get("conn_ceiling"))
    arrays = dict(freqs=spec.freqs, target_log=tgt, conn_data=conn, weights=spec.weights)
    if fit.stuck_at_penalty:
        out["error"] = "nessuna soluzione stabile trovata"
        P.note("nessuna soluzione stabile: mi fermo")
        P.close()
        return dict(summary=out, arrays=arrays)
    out.update(theta=fit.theta, loss=fit.loss, gain=fit.gain, floor=fit.floor, floor_share=fit.floor_share, n_eval=fit.n_eval,
               description=exploration.describe_solution(spec, fit.theta))
    arrays["model_log"] = fit.model_log_psd
    cm = model_connectivity_of(spec, fit.theta, fit.gain, fit.floor)
    arrays["conn_model"] = cm
    out["connectivity"] = connectivity.topography_similarity(conn, cm)
    if "conn_data_freq" in data:
        cf, r = connectivity_by_freq(spec, fit.theta, fit.gain, fit.floor, data["conn_data_freq"])
        if cf is not None:
            arrays.update(conn_data_freq=data["conn_data_freq"], conn_model_freq=cf)
            out.update(conn_by_freq=r, conn_ceiling_freq=data["conn_ceiling_freq"])
    P.note(f"✓ fit principale   errore {fit.loss:.3g}   connettivita' r={out['connectivity']['pearson']:.2f}   ({fmt_time(time.time() - t0)})")
    out["stage"] = "fit"
    if checkpoint:
        checkpoint(dict(summary=out, arrays=arrays), "fit")
    if do_explore:
        part("limiti del regime")
        with P.fit("limiti del regime", timed=False):
            ex = exploration.explore_from_minimum(spec, tgt, fit, workers=workers, **(explore_kw or {}))
        P.note("✓ limiti del regime")
        out["limits"] = exploration.limits_table(ex)
        out["explored"] = {k: {str(d): dict(rows=o["rows"], limit=o["limit"]) for d, o in dd.items()} for k, dd in ex.items()}
        out["stage"] = "esplorazione"
        if checkpoint:
            checkpoint(dict(summary=out, arrays=arrays), "esplorazione")
    if do_split:
        part("split-half")
        out["split_half"] = fitting.split_half_fit(
            spec, data["subject_log_psd"], n_split, seed, subject_conn=data.get("per_subject_conn"),
            conn_model=model_connectivity_of, maxiter=maxiter, popsize=popsize, workers=workers,
            scan_time_scale=scan if spec.bounds_preset == "wide" else 0)
        out["stage"] = "split-half"
        held = [r["loss_B"] for r in out["split_half"] if not r["stuck"]]
        P.note(f"✓ split-half   errore mediano sulla meta' non usata {np.median(held) if held else float('nan'):.3g}")
        if checkpoint:
            checkpoint(dict(summary=out, arrays=arrays), "split-half")
    if do_nulls:
        part("controlli nulli")
        rows = []
        out["nulls"] = rows                              # si riempie passo passo (salvataggi parziali)
        for name, sp in sps.items():
            base, _, k = name.partition(" #")
            shown = f"{base} {k or 1} di {n_surrogates}" if f"{base} #2" in sps else base
            with P.fit(shown) if name != "modello completo" else nullcontext():
                f = fit if name == "modello completo" else fit_group(
                sp, tgt, seed=seed, maxiter=maxiter, popsize=popsize, workers=workers, scan_time_scale=scan if spec.bounds_preset == "wide" else 0,
                x0=np.array([fit.theta["G"], fit.theta["drive"], fit.theta["time_scale"]]))
            if f.stuck_at_penalty:
                rows.append(dict(nome=name, loss=float("nan"), conn_pearson=float("nan"), nota="nessuna soluzione stabile"))
                continue
            c = model_connectivity_of(sp, f.theta, f.gain, f.floor)
            r = connectivity.topography_similarity(conn, c)["pearson"] if c is not None and np.ptp(c) > 0 else float("nan")
            by_f = connectivity_by_freq(sp, f.theta, f.gain, f.floor, data["conn_data_freq"])[1] if "conn_data_freq" in data else None
            rows.append(dict(nome=name, loss=f.loss, conn_pearson=r, G=f.theta["G"], drive=f.theta["drive"], time_scale=f.theta["time_scale"], conn_by_freq=by_f))
            out["stage"] = f"null: {name}"
            out["nulls_summary"] = summarise_nulls(rows)
            if checkpoint:
                checkpoint(dict(summary=out, arrays=arrays), name)
    if do_nulls:
        P.note("✓ controlli nulli")
    out["stage"] = "completato"
    if checkpoint:
        checkpoint(dict(summary=out, arrays=arrays), "completato")
    P.close()
    return dict(summary=out, arrays=arrays)


# ----------------------------------------------------------------------------------------------
# salvataggio
# ----------------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def save_run(run_dir: str | Path, result: dict, extra: dict | None = None) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(result["summary"], **(extra or {}))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default, ensure_ascii=False), encoding="utf-8")
    np.savez(run_dir / "arrays.npz", **{k: v for k, v in result["arrays"].items() if v is not None})
    return run_dir


def load_run(run_dir: str | Path) -> tuple[dict, dict]:
    run_dir = Path(run_dir)
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    z = np.load(run_dir / "arrays.npz", allow_pickle=True)
    return s, {k: z[k] for k in z.files}


def explored_from_summary(summary: dict) -> dict:
    """Ricostruisce la struttura {param: {+1/-1: {rows, limit}}} (le chiavi JSON sono stringhe)."""
    out = {}
    for k, dd in summary.get("explored", {}).items():
        out[k] = {int(d): dict(rows=[dict(r, state=tuple(r["state"])) for r in o["rows"]], limit=o["limit"]) for d, o in dd.items()}
    return out
