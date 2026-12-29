"""Recupero dei parametri e dei modelli (brief sez. 9): genero dati con parametri NOTI e li rifitto con la stessa pipeline.

Uso (dalla radice):
    python scripts/08_recovery.py --model wc --n-truths 10 --workers -1
    python scripts/08_recovery.py --model jr --cross --workers -1        # fitta anche con l'ALTRO modello (WC vs JR)
Usa l'anatomia vera se c'e' (--synthetic per quella finta, solo per provare il codice).
I "veri" sono estratti a caso dentro i limiti PROPOSTI (configs/models.yaml), tenendo solo reti stabili; il fit parte dai
limiti larghi, senza conoscere il vero. Ai dati si aggiunge il rumore di stima di una media su `--segments` segmenti.
Scrive results/recupero/{tabelle,report,figure}/. NB: con l'anatomia finta il risultato verifica solo il codice.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import lemon, plots  # noqa: E402
from src import versions  # noqa: E402
from src.config import fitspec_from_config, load_configs  # noqa: E402
from src.fitting import fit_group, predict_psd_dyn, spec_bounds, synthetic_target  # noqa: E402
from src.progress import P  # noqa: E402
from src.synthetic import load_real_anatomy, synthetic_anatomy  # noqa: E402

NAMES = ("G", "drive", "time_scale")


def draw_truths(spec, n: int, seed: int, max_tries: int = 2000) -> list[dict]:
    rng = np.random.default_rng(seed)
    bounds = spec_bounds(spec)
    out = []
    for _ in range(max_tries):
        th = {k: float(rng.uniform(*b)) for k, b in zip(NAMES, bounds)}
        if predict_psd_dyn(spec, *th.values())[0] is not None:
            out.append(th)
            if len(out) == n:
                return out
    raise RuntimeError(f"trovate solo {len(out)} reti stabili su {max_tries} tentativi: restringere i limiti")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["wc", "jr"], default="wc")
    ap.add_argument("--variant", choices=["wc_slow", "wc_fast"], default=None, help="solo WC: stessi limiti di velocita' dei fit (06)")
    ap.add_argument("--n-truths", type=int, default=10)
    ap.add_argument("--segments", type=int, default=200, help="segmenti mediati: fissa il rumore di stima (0 = nessuno)")
    ap.add_argument("--floor-rel", type=float, default=0.0, help="fondo di misura, come frazione della potenza mediana")
    ap.add_argument("--cross", action="store_true", help="fitta ogni dato anche con l'altro modello")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--scan", type=int, default=16)
    ap.add_argument("--seed", type=int, default=69)
    a = ap.parse_args()
    if a.variant and a.model != "wc":
        ap.error("--variant vale solo per --model wc")
    cfg = load_configs()
    an = synthetic_anatomy(n=12, n_channels=8, seed=a.seed) if a.synthetic else load_real_anatomy(ROOT / "data/external")
    kw = dict(window_s=lemon.EPOCH_S)                           # stessa finestra spettrale dei dati LEMON
    gen = fitspec_from_config(a.model, an, cfg, variant=a.variant, bounds_preset="proposed", **kw)
    fit_models = [a.model] + ([m for m in ("wc", "jr") if m != a.model] if a.cross else [])
    specs = {m: fitspec_from_config(m, an, cfg, variant=a.variant if m == "wc" else None, **kw) for m in fit_models}
    name = a.model + (f"_{a.variant}" if a.variant else "") + ("_finta" if a.synthetic else "")
    out = ROOT / "results/recupero"
    versions.keep(out)
    for d in ("tabelle", "report", "figure"):
        (out / d).mkdir(parents=True, exist_ok=True)

    rows = []
    P.open(f"recupero {name}", a.n_truths * len(specs), out / "progresso.json")
    for i, th in enumerate(draw_truths(gen, a.n_truths, a.seed)):
        p, _ = predict_psd_dyn(gen, *th.values())
        floor = a.floor_rel * float(np.median(p))
        tgt = synthetic_target(gen, th, 1.0, floor, a.segments or None, a.seed + i)
        errors, found = {}, None
        P.part(f"prova {i + 1} di {a.n_truths}")
        for m, sp in specs.items():
            with P.fit(f"fit {m.upper()}"):
                r = fit_group(sp, tgt, seed=a.seed + i, maxiter=a.maxiter, popsize=a.popsize, workers=a.workers, scan_time_scale=a.scan)
            errors[m] = r.loss
            if m == a.model:
                found = r.theta
            rows.append(dict(prova=i, modello_vero=a.model, modello_fit=m, true_G=th["G"], est_G=r.theta["G"],
                             true_drive=th["drive"], est_drive=r.theta["drive"], true_ts=th["time_scale"],
                             est_ts=r.theta["time_scale"], loss=r.loss, floor_share=r.floor_share, stuck=r.stuck_at_penalty))
        arrows = "   ".join(f"{lab} {th[k]:.3g}→{found[k]:.3g}" for lab, k in (("G", "G"), ("spinta", "drive"), ("velocità", "time_scale")))
        P.note(f"✓ prova {i + 1}   {arrows}   errore " + " / ".join(f"{m.upper()} {e:.3g}" for m, e in errors.items()))
        pd.DataFrame(rows).to_csv(out / "tabelle" / f"recupero_{name}.csv", index=False)   # salvataggio a ogni prova

    P.close()
    df = pd.DataFrame(rows)
    same = df[df.modello_fit == a.model]
    lines = [f"# Recupero dei parametri, {a.model.upper()}" + (" (anatomia FINTA: solo verifica del codice)" if a.synthetic else ""),
             "", f"- prove: {len(same)}, segmenti: {a.segments}, fondo relativo: {a.floor_rel}", "",
             "| parametro | errore assoluto mediano | correlazione vero-stimato |", "| --- | --- | --- |"]
    for label, t, e in (("G", "true_G", "est_G"), ("drive", "true_drive", "est_drive"), ("scala temporale", "true_ts", "est_ts")):
        r = np.corrcoef(same[t], same[e])[0, 1] if len(same) > 2 else float("nan")
        lines.append(f"| {label} | {np.median(np.abs(same[t] - same[e])):.4g} | {r:.3f} |")
    if a.cross:
        wide = df.pivot(index="prova", columns="modello_fit", values="loss")
        other = [m for m in fit_models if m != a.model][0]
        lines += ["", f"Recupero del modello: il modello vero ({a.model}) ha loss minore di {other} in "
                      f"{int((wide[a.model] < wide[other]).sum())} prove su {len(wide)}."]
    (out / "report" / f"recupero_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plots.fig_recovery(out / "figure" / f"recupero_{name}.png", same.to_dict("records"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
