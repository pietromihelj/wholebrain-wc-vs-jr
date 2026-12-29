"""Quanto deve pesare la penalita' del fit per regione? Per ogni valore: un fit dai parametri comuni, alcuni da punti di
partenza a caso e uno su dati finti (recupero). Stessa procedura per JR e WC.
Scrive results/fit/penalita_<modello>/{report,figure}/. Avvisi ed errori: results/log/avvisi.log.

    python scripts/13_penalty_sweep.py                          # JR e WC (serie nuova: quella vecchia va in results/versioni/)
    python scripts/13_penalty_sweep.py --resume                 # continua una serie interrotta
    python scripts/13_penalty_sweep.py --models wc              # solo WC
Le partenze coprono tutto l'intervallo dei parametri, da lento a veloce (una per fascia di scala temporale); le tabelle
riportano il fit con l'errore piu' basso.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features, regional  # noqa: E402
from src import versions  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.progress import P  # noqa: E402
from src.warnlog import LOG  # noqa: E402
from src.synthetic import load_real_anatomy  # noqa: E402

FIT = ROOT / "results/fit"


def run(model, name, extra, iters):
    rel = f"penalita_{model}/grezzi/{name}"
    d = FIT / rel / "grezzi"
    rel = str(FIT / rel)
    with P.fit(f"{model} {name}", timed=not (d / "summary.json").exists()):
        if not (d / "summary.json").exists():
            res = subprocess.run([sys.executable, str(ROOT / "scripts/12_fit_regional.py"), "--model", model, "--name", rel,
                                  "--iter", str(iters), "--no-bar", *extra], capture_output=True, text=True)
            if res.returncode:                      # il dettaglio e' gia' nel log, scritto dal processo figlio
                why = (res.stderr.strip().splitlines() or ["?"])[-1]
                warnings.warn(f"{model} {name} fallito: {why}")
                P.note(f"FALLITO {model} {name}: {why}")
                return None
    return json.load(open(d / "summary.json")), np.load(d / "arrays.npz")


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=["jr", "wc"], default=["jr", "wc"])
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.05, 0.2, 0.5, 1.0, 2.0])
    ap.add_argument("--zones", type=int, default=5, help="punti di partenza: uno per fascia di scala temporale")
    ap.add_argument("--points", type=int, default=512, help="punti provati per scegliere le partenze")
    ap.add_argument("--iter", type=int, default=1500)
    ap.add_argument("--resume", action="store_true", help="continua una serie interrotta invece di iniziarne una nuova")
    a = ap.parse_args()
    for model in a.models:
        versions.keep(FIT / f"penalita_{model}", move=not a.resume)
    versions.keep(FIT / "penalita_progresso.json")
    os.environ["VERSIONI_OFF"] = "1"                 # i fit lanciati da qui non devono ricopiare tutto
    anat = load_real_anatomy(ROOT / "data/external")
    P.open("penalita'", len(a.models) * (len(a.penalties) * (a.zones + 1) + 1), FIT / "penalita_progresso.json")
    for model in a.models:
        P.part(f"modello {model}")
        sweep(model, a, anat)
    P.close()


def find_starts(model, a, anat):
    """Partenze su tutto l'intervallo, calcolate una volta per modello e salvate (stesse per ogni penalita')."""
    path = FIT / f"penalita_{model}" / "partenze.json"
    with P.fit(f"{model} partenze", timed=not path.exists()):
        if not path.exists():
            z = np.load(ROOT / "data/processed/lemon_ec_features.npz", allow_pickle=True)
            freqs = np.asarray(z["freqs"], float)
            Cn, _ = normalize_connectome(anat.C, "mean_strength")
            net = regional.MODELS[model](Cn, anat.D, anat.L, freqs, 
                                         device="cuda" if torch.cuda.is_available() else "cpu")
            (tlp, tic, ne_fit), _ = regional.subject_split(z)             # solo i soggetti del fit
            net.set_epochs(ne_fit)
            train = np.arange(anat.L.shape[0])
            starts = regional.explore(net, tlp, tic,
                                      features.fit_weights(freqs), train, a.points, a.zones, progress=P.frac)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(starts, indent=1))
    starts = json.loads(path.read_text())
    for c in starts:
        P.note(f"{model} partenza: scala {c['time_scale']:.2f}  G {c['G']:.3g}  spinta {c['drive']:.3g}  errore {c['score']:.2f}")
    return starts


def start_args(c):
    return ["--start", *(str(c[k]) for k in ("G", "drive", "time_scale", "gain", "floor"))]


def sweep(model, a, anat):
    rows = []
    starts = find_starts(model, a, anat)
    for lam in a.penalties:
        pen = ["--penalty", str(lam)]
        fits = [run(model, f"lemon_{lam:g}_zona{j}", pen + start_args(c), a.iter) for j, c in enumerate(starts)]
        fits = sorted((f for f in fits if f), key=lambda f: f[0]["loss"])          # il primo e' il migliore
        best = min(starts, key=lambda c: c["score"])
        syn = run(model, f"sintetico_{lam:g}_zone", pen + start_args(best) + ["--synthetic"], a.iter)
        if not fits:
            continue
        def band(f, key, name="alfa 8-13"):
            return next(x for x in f[0]["tables"]["fine"] if x["banda"] == name)[key]
        def mean(key, name="alfa 8-13"):
            return float(band(fits[0], key, name))              # valori del fit migliore
        row = dict(penalita=lam, avvii=len(fits), spettro_fit=mean("spettro_fit", "tutto 2-30"),
                   spettro_verifica=mean("spettro_verifica", "tutto 2-30"), alfa_verifica=mean("spettro_verifica"),
                   spettro_tetto=mean("spettro_tetto", "tutto 2-30"), r_tetto=mean("sincronia_r_tetto"),
                   forza_sinc=mean("sincronia_forza_verifica"), forza_solo_stima=mean("forza_solo_stima_verifica"),
                   r_mappa=mean("sincronia_r_verifica"), r_solo_stima=mean("r_solo_stima_verifica"))
        for k in regional.PARAMS:
            v = [np.log(f[1][k]) for f in fits]
            row[f"sparsi_{k}"] = float(np.mean([x.std() for x in v]))
            row[f"accordo_{k}"] = float(np.mean([r(x, y) for x, y in itertools.combinations(v, 2)])) if len(v) > 1 else np.nan
            row[f"recupero_{k}"] = r(np.log(syn[1][f"true_{k}"]), np.log(syn[1][k])) if syn else np.nan
            row[f"gradiente_{k}"] = r(v[0], anat.h)
            row[f"dietro_davanti_{k}"] = r(v[0], anat.centroids[:, 1])
        rows.append(row)

    if not rows:
        P.note(f"{model}: nessun fit riuscito, vedi results/log/avvisi.log")
        return
    out = FIT / f"penalita_{model}"
    (out / "report").mkdir(parents=True, exist_ok=True)
    (out / "figure").mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    text = [f"# Prove sulla penalita' del fit per regione: {model}", "",
            "spettro/alfa = fattore di errore (1 = perfetto). sparsi = deviazione standard del logaritmo tra regioni.",
            "spettro e sincronia: fit migliore. accordo = correlazione dei valori regionali tra partenze diverse (1 = stessa soluzione). recupero = vero-stimato su dati finti.",
            "gradiente, dietro_davanti = correlazione dei valori (fit migliore) con le due mappe anatomiche.", "",
            "| quantita' | " + " | ".join(f"{x['penalita']:g}" for x in rows) + " |", "|---|" + "---|" * len(rows)]
    text += [f"| {c} | " + " | ".join(f"{x[c]:.2f}" for x in rows) + " |" for c in cols[1:]]
    (out / "report" / "penalita.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    lam = [x["penalita"] for x in rows]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    def draw(axis, keys, labels, title):
        for k, lab in zip(keys, labels):
            axis.plot(lam, [x[k] for x in rows], "--" if "solo_stima" in k else "o-", label=lab)
        axis.set_xscale("log")
        axis.set_title(title, loc="left")
        axis.set_xlabel("penalita'")
        axis.legend(frameon=False)
    it = ["spinta", "scala temporale", "rumore"]
    draw(ax[0, 0], ["spettro_fit", "spettro_verifica", "alfa_verifica"], ["soggetti del fit", "soggetti di verifica", "alfa, verifica"], "A  Errore di spettro (basso = meglio)")
    draw(ax[0, 1], ["forza_sinc", "forza_solo_stima", "r_mappa", "r_solo_stima"], ["forza", "forza senza sincronia vera", "mappa", "mappa senza sincronia vera"], "B  Sincronia in alfa, verifica")
    draw(ax[0, 2], [f"sparsi_{k}" for k in regional.PARAMS], it, "C  Quanto differiscono le regioni")
    draw(ax[1, 0], [f"accordo_{k}" for k in regional.PARAMS], it, "D  Avvii diversi: stessa soluzione?")
    draw(ax[1, 1], [f"recupero_{k}" for k in regional.PARAMS], it, "E  Dati finti: valori ritrovati?")
    draw(ax[1, 2], [f"gradiente_{k}" for k in regional.PARAMS], it, "F  Correlazione col gradiente")
    fig.suptitle(f"{model}. Come leggerla: si cerca una penalita' con errore basso (A), soluzione che non dipende dalla partenza (D) e valori ritrovabili (E).")
    fig.savefig(out / "figure" / "penalita.png", dpi=120)
    plt.close(fig)
    P.note(f"{model}: {out / 'figure' / 'penalita.png'}")


if __name__ == "__main__":
    main()
