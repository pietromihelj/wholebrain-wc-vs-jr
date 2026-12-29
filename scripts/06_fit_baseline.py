"""Fit di gruppo (dati veri LEMON o sintetici), connettivita' predetta, esplorazione dal minimo e null.

Uso:
    # PROVA su dati sintetici a 68 regioni (nessun dato necessario; la simulazione non lineare genera l'"EEG")
    python scripts/06_fit_baseline.py --source synthetic --model wc --workers -1
    # SU LEMON (dopo 05_extract_lemon_features.py e con data/external/ costruito)
    python scripts/06_fit_baseline.py --source lemon --model wc --observe both --workers -1
Scrive results/fit/<nome>/grezzi/{summary.json,arrays.npz}; le figure: python scripts/07_make_figures.py <nome>.

Opzioni utili: --bounds wide|proposed (default wide: scelta di Pietro), --skip-explore, --skip-nulls, --maxiter, --popsize.
`--observe both` (solo WC) rifa' tutto con l'EEG = E e con l'EEG = E - I (sensibilita', brief 5.1).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import pipeline  # noqa: E402
from src import versions  # noqa: E402
from src.config import fitspec_from_config, load_configs  # noqa: E402
from src.synthetic import load_real_anatomy, synthetic_anatomy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "lemon"], default="synthetic")
    ap.add_argument("--model", choices=["wc", "jr"], default="wc")
    ap.add_argument("--observe", choices=["E", "E-I", "both"], default="E", help="solo WC: variabile che genera l'EEG")
    ap.add_argument("--n", type=int, default=68, help="regioni (sintetico)")
    ap.add_argument("--channels", type=int, default=61, help="canali (sintetico)")
    ap.add_argument("--sim-T", type=float, default=120.0, help="durata della simulazione che genera i dati sintetici (s)")
    ap.add_argument("--floor", type=float, default=0.0, help="fondo di osservazione dei dati sintetici (densita' unilaterale)")
    ap.add_argument("--features", default=str(ROOT / "data/processed/lemon_ec_features.npz"))
    ap.add_argument("--bounds", choices=["wide", "proposed"], default="wide")
    ap.add_argument("--workers", type=int, default=1, help="processi paralleli (-1 = tutti i core)")
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--seed", type=int, default=69)
    ap.add_argument("--name", default=None)
    ap.add_argument("--skip-explore", action="store_true")
    ap.add_argument("--skip-nulls", action="store_true")
    ap.add_argument("--variant", choices=["wc_slow", "wc_fast"], default=None, help="solo WC: limiti della scala temporale (brief 5.1)")
    ap.add_argument("--surrogates", type=int, default=20, help="repliche dei null casuali (connettoma e ritardi rimescolati)")
    ap.add_argument("--split-half", type=int, default=5, help="ripetizioni fit su meta' A / verifica su meta' B (solo LEMON)")
    a = ap.parse_args()
    if a.variant and a.model != "wc":
        ap.error("--variant vale solo per --model wc")
    cfg = load_configs()
    freqs = np.arange(2.0, 30.01, 1.0)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if a.model == "wc" and a.observe == "both":
        obs_list = ["E", "E-I"]
    elif a.model == "wc":
        obs_list = [a.observe]
    else:
        obs_list = [None]
    if a.source == "synthetic":
        an = synthetic_anatomy(n=a.n, n_channels=a.channels, seed=a.seed)
    else:
        an = load_real_anatomy(ROOT / "data/external")
    for obs in obs_list:
        node_kw = {"observe": obs} if obs else {}
        name = a.name or f"{a.source}_{a.model}" + (f"_{obs}" if obs else "") + (f"_n{a.n}" if a.source == "synthetic" else "")
        if a.variant and not a.name:
            name += f"_{a.variant}"
        if a.name and len(obs_list) > 1:
            name = f"{a.name}_{obs}"
        t0 = time.time()
        if a.source == "synthetic":
            truth = pipeline.DEFAULT_TRUTH[a.model]
            print(f"[{name}] genero i dati sintetici (simulazione non lineare {a.sim_T:.0f} s, {a.n} regioni)...", flush=True)
            data = pipeline.synthetic_recording(an, a.model, truth, freqs, T=a.sim_T, floor=a.floor, seed=a.seed, node_kw=node_kw)
        else:
            data = pipeline.group_from_features(a.features, seed=a.seed)
        spec = fitspec_from_config(a.model, an, cfg, variant=a.variant, freqs=data.get("freqs", freqs), node_kw=node_kw,
                                   bounds_preset=a.bounds, window_s=data.get("window_s"))
        versions.keep(ROOT / "results/fit" / name)
        def checkpoint(res, stage, name=name, t0=t0, data=data):
            """Salva il risultato parziale dopo ogni passo: un'interruzione non butta via il lavoro fatto."""
            if "ch_names" in data:
                res["arrays"]["ch_names"] = np.array(data["ch_names"])
            if "subject_log_psd" in data:
                res["arrays"]["subject_log_psd"] = data["subject_log_psd"]
                res["arrays"]["spectrum_ceiling_losses"] = data["spectrum_ceiling"]["losses"]
            pipeline.save_run(ROOT / "results/fit" / name / "grezzi", res,
                              dict(source=a.source, elapsed_s=round(time.time() - t0, 1), truth=data.get("truth"),
                                   git=commit, args=vars(a), config=cfg))

        res = pipeline.analyse(spec, data, workers=a.workers, maxiter=a.maxiter, popsize=a.popsize, seed=a.seed,
                               do_explore=not a.skip_explore, do_nulls=not a.skip_nulls, checkpoint=checkpoint,
                               n_surrogates=a.surrogates, n_split=a.split_half,
                               label=name, status_path=ROOT / "results/fit" / name / "progresso.json")
        d = ROOT / "results/fit" / name / "grezzi"
        print(f"[{name}] fatto in {time.time() - t0:.0f} s -> {d}", flush=True)


if __name__ == "__main__":
    main()          # necessario su Windows: i processi paralleli rilanciano il modulo
