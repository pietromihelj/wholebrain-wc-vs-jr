"""Il modello sa riprodurre spettro e mappa di sincronia? Tre obiettivi (solo spettro, spettro e mappa, solo mappa), su dati
finti e dati veri, per JR e WC, con le stesse partenze e gli stessi passi. Criteri fissati prima (memory/teorica.md,
2026-12-30). Scrive results/fit/capacita_<modello>/{report,figure}/. Avvisi ed errori: results/log/avvisi.log.

    python scripts/14_capacity.py                 # tutto (JR e WC, 60 fit)
    python scripts/14_capacity.py --resume        # continua una serie interrotta
    python scripts/14_capacity.py --models wc

Dati finti: parametri noti (una partenza con valori diversi tra regioni), scelti perche' la loro mappa sia il piu' possibile
diversa da quella di un modello senza sincronia vera. Rumore di misura = lo scarto vero tra le due meta' dei soggetti LEMON
(+ meta' scarto sui "soggetti del fit", - meta' sui "soggetti di verifica").
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features, regional, versions  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.progress import P  # noqa: E402
from src.synthetic import load_real_anatomy  # noqa: E402

_spec = importlib.util.spec_from_file_location("sweep", ROOT / "scripts/13_penalty_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)                     # si riusano le partenze e il lancio dei fit della serie di penalita'

FIT = ROOT / "results/fit"
OBJECTIVES = dict(spettro=["--w-sync", "0"], entrambi=[], mappa=["--w-spec", "0"])
DATA = ("finti", "veri")
ALPHA = "alfa 8-13"
# criteri fissati prima dei fit
SYN_MAP, SYN_SPEC, REAL_MARGIN, REAL_SPEC = 0.9, 1.09, 0.1, 1.10


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def alpha_map(ic, freqs):
    """Mappa di sincronia in alfa: un valore per coppia di canali."""
    m = (freqs >= 8) & (freqs <= 13)
    return ic[m].mean(0)[np.triu_indices(ic.shape[1], 1)]


def build_target(model_name, starts, anat, path):
    """Sceglie i parametri veri e salva il bersaglio finto. Candidati: ogni partenza, G x (1, 2, 4), due semi; si tengono quelli
    stabili e con mappa distinguibile dal rumore (tetto >= 0,95), poi il meno simile al riferimento senza sincronia vera."""
    z = np.load(ROOT / "data/processed/lemon_ec_features.npz", allow_pickle=True)
    freqs = np.asarray(z["freqs"], float)
    (tlp, tic, ne_fit), (vlp, vic, ne_ver) = regional.subject_split(z)
    noise_lp, noise_ic = (tlp - vlp) / 2, (tic - vic) / 2
    Cn, _ = normalize_connectome(anat.C, "mean_strength")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = regional.MODELS[model_name](Cn, anat.D, anat.L, freqs, n_epochs=ne_fit, device=dev)
    best = None
    grid = [(j, mult, seed) for j in range(len(starts)) for mult in (1.0, 2.0, 4.0) for seed in (69, 70)]
    for i, (j, mult, seed) in enumerate(grid):
        P.frac((i + 1) / len(grid))
        c = starts[j]
        G = c["G"] * mult
        try:
            model.init_fixed_point(G, c["drive"], c["time_scale"])
            par = regional.Params(anat.n, G, c["drive"], c["time_scale"], c["gain"], c["floor"], device=dev)
            rng = np.random.default_rng(seed)
            with torch.no_grad():
                for k, v in par.dev.items():
                    v += torch.as_tensor(rng.normal(0, regional.PRIOR_SD[k] / 2, anat.n), device=dev)
                G_t, drive, ts, sigma = par.physical()
                Sx = model.cross_spectrum(G_t, drive, ts, sigma)
                out = {}
                for tag, ne in (("v", ne_ver), ("t", ne_fit)):
                    model.set_epochs(ne)
                    lp, ic = model.observe(Sx, par.log_gain2, par.log_floor)
                    out[tag] = lp.cpu().numpy(), ic.cpu().numpy()
                ref = model.observe(Sx, par.log_gain2, par.log_floor, True)[1].cpu().numpy()
            if not model.stable(float(G_t), drive.cpu().numpy(), ts.cpu().numpy()):
                continue
        except RuntimeError:
            continue
        data = dict(tlp=out["t"][0] + noise_lp, tic=np.clip(out["t"][1] + noise_ic, 0, 1),
                    vlp=out["v"][0] - noise_lp, vic=np.clip(out["v"][1] - noise_ic, 0, 1))
        ceiling = corr(alpha_map(data["tic"], freqs), alpha_map(data["vic"], freqs))
        reference = corr(alpha_map(ref, freqs), alpha_map(data["vic"], freqs))
        key = (ceiling < 0.95, reference)                   # prima chi ha una mappa misurabile, poi il riferimento piu' basso
        if best is None or key < best[0]:
            meta = dict(partenza=j, G=float(G_t), moltiplicatore=mult, seme=seed, tetto_mappa=ceiling, riferimento=reference)
            best = key, data, dict(drive=drive.cpu().numpy(), time_scale=ts.cpu().numpy(), sigma=sigma.cpu().numpy()), meta
    if best is None:
        raise SystemExit(f"{model_name}: nessun parametro finto stabile")
    _, data, truth, meta = best
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data, **{f"true_{k}": v for k, v in truth.items()})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def measures(f, freqs):
    """Numeri di un fit sui soggetti di verifica."""
    summary, arr = f
    band = {x["banda"]: x for x in summary["tables"]["fine"]}
    out = dict(spettro=band["tutto 2-30"]["spettro_verifica"], mappa=band[ALPHA]["sincronia_r_verifica"],
               riferimento=band[ALPHA]["r_solo_stima_verifica"], tetto=band[ALPHA]["sincronia_r_tetto"],
               forza=band[ALPHA]["sincronia_forza_verifica"], fermato=summary["reverts"] > 40)
    for k in regional.PARAMS:
        out[f"recupero_{k}"] = corr(np.log(arr[f"true_{k}"]), np.log(arr[k])) if f"true_{k}" in arr.files else np.nan
    return out


def passes(data, objective, m, spec_only):
    """True se il fit supera i criteri che riguardano il suo obiettivo."""
    if data == "finti":
        spec_ok, map_ok = m["spettro"] <= SYN_SPEC, m["mappa"] >= SYN_MAP
    else:
        spec_ok = spec_only is not None and m["spettro"] <= REAL_SPEC * spec_only
        map_ok = m["mappa"] >= m["riferimento"] + REAL_MARGIN
        if objective == "spettro":                          # per i dati veri il solo spettro e' il termine di paragone
            return None
    return dict(spettro=spec_ok, entrambi=spec_ok and map_ok, mappa=map_ok)[objective]


def capacity(model, a, anat, root):
    out = root / f"capacita_{model}"
    starts = sweep.find_starts(model, a, anat)
    target = out / "grezzi" / "bersaglio.npz"
    with P.fit(f"{model} dati finti", timed=False):
        if not target.exists():
            build_target(model, starts, anat, target)
    meta = json.loads(target.with_suffix(".json").read_text())
    P.note(f"{model} dati finti: partenza {meta['partenza']}, G {meta['G']:.3g}, riferimento {meta['riferimento']:.2f}, tetto {meta['tetto_mappa']:.2f}")

    runs, freqs = {}, None
    for data in DATA:
        for obj, extra in OBJECTIVES.items():
            fits = []
            for j, c in enumerate(starts):
                args = ["--penalty", str(a.penalty), *sweep.start_args(c), *extra]
                if data == "finti":
                    args += ["--target", str(target)]
                f = sweep.run(model, str(out / "grezzi" / f"{data}_{obj}_zona{j}"), args, a.iter)
                if f:
                    fits.append((j, f))
            runs[data, obj] = sorted(fits, key=lambda x: x[1][0]["loss"])     # il primo e' il migliore sui soggetti del fit
    report(model, out, meta, runs)


def report(model, out, meta, runs):
    rows = []
    for data in DATA:
        best_spec = runs[data, "spettro"]
        spec_only = measures(best_spec[0][1], None)["spettro"] if best_spec else None
        for obj in OBJECTIVES:
            fits = runs[data, obj]
            if not fits:
                continue
            ms = [measures(f, None) for _, f in fits]
            ok = [passes(data, obj, m, spec_only) for m in ms]
            row = dict(dati=data, obiettivo=obj, **ms[0], partenza=fits[0][0], avvii=len(fits), fermati=sum(m["fermato"] for m in ms),
                       avvii_ok="-" if ok[0] is None else f"{sum(ok)}/{len(ok)}",
                       esito="paragone" if ok[0] is None else ("superato" if ok[0] else "non superato"))
            rows.append(row)
    if not rows:
        P.note(f"{model}: nessun fit riuscito, vedi results/log/avvisi.log")
        return
    cols = ["dati", "obiettivo", "esito", "avvii_ok", "spettro", "mappa", "riferimento", "tetto", "forza",
            *(f"recupero_{k}" for k in regional.PARAMS), "partenza", "avvii", "fermati"]

    def cell(v):
        if isinstance(v, float):
            return "-" if np.isnan(v) else f"{v:.2f}"
        return str(v)

    text = [f"# Capacita' di {model}: spettro e mappa di sincronia", "",
            "Numeri sui soggetti di verifica, fit con errore piu' basso sul proprio obiettivo. spettro = fattore di errore (1 = perfetto);",
            "mappa = correlazione della sincronia in alfa tra le coppie di canali; riferimento = stesso modello senza sincronia vera.", "",
            f"Criteri (fissati prima). Finti: mappa >= {SYN_MAP}, spettro <= {SYN_SPEC}. Veri: mappa >= riferimento + {REAL_MARGIN},",
            f"spettro <= {REAL_SPEC} x quello del fit sul solo spettro. Conta solo cio' che il fit aveva come obiettivo.", "",
            f"Dati finti: partenza {meta['partenza']}, G {meta['G']:.3g}; riferimento {meta['riferimento']:.2f} (piu' e' basso, piu' la prova e' severa), "
            f"tetto {meta['tetto_mappa']:.2f}. Il fit dalla stessa partenza parte vicino al vero: guardare la colonna partenza.", "",
            "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    text += ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows]
    (out / "report").mkdir(parents=True, exist_ok=True)
    (out / "figure").mkdir(parents=True, exist_ok=True)
    (out / "report" / "capacita.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for i, data in enumerate(DATA):
        sel = [r for r in rows if r["dati"] == data]
        x = np.arange(len(sel))
        names = [r["obiettivo"] for r in sel]
        ax[i, 0].bar(x, [r["spettro"] for r in sel], color="#4a6fa5")
        ax[i, 0].axhline(SYN_SPEC if data == "finti" else 1.0, color="k", ls="--", lw=1)
        ax[i, 0].set_ylim(1, None)
        ax[i, 0].set_title(f"Dati {data}: errore di spettro (basso = meglio)", loc="left")
        ax[i, 1].bar(x - 0.2, [r["mappa"] for r in sel], 0.4, color="#c4420f", label="modello")
        ax[i, 1].bar(x + 0.2, [r["riferimento"] for r in sel], 0.4, color="#9aa1ad", label="senza sincronia vera")
        if sel:
            ax[i, 1].axhline(sel[0]["tetto"], color="k", ls="--", lw=1, label="tetto")
        ax[i, 1].set_title(f"Dati {data}: mappa di sincronia in alfa (alto = meglio)", loc="left")
        ax[i, 1].legend(frameon=False)
        for a_ in ax[i]:
            a_.set_xticks(x, names)
    fig.suptitle(f"{model}. Riga sopra: prova del metodo. Riga sotto: dati veri. La barra arancio deve superare quella grigia.")
    fig.savefig(out / "figure" / "capacita.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(2, 4, figsize=(17, 8.5), constrained_layout=True)
    for i, data in enumerate(DATA):
        have = [o for o in OBJECTIVES if runs[data, o]]
        if not have:
            continue
        freqs = runs[data, have[0]][0][1][1]["freqs"]
        m = (freqs >= 8) & (freqs <= 13)
        maps = [("bersaglio (verifica)", runs[data, have[0]][0][1][1]["verify_ic"])]
        maps += [(o, runs[data, o][0][1][1]["model_ic"]) for o in have]
        for a_, (name, ic) in zip(ax[i], maps):
            mat = ic[m].mean(0)
            np.fill_diagonal(mat, np.nan)
            im = a_.imshow(mat, cmap="viridis")             # ogni mappa ha la sua scala: si confronta il disegno
            a_.set_title(f"{data}: {name}", loc="left")
            fig.colorbar(im, ax=a_, shrink=0.8)
    fig.suptitle(f"{model}. Sincronia in alfa tra coppie di elettrodi: il modello deve ripetere il disegno della prima colonna.")
    fig.savefig(out / "figure" / "mappe.png", dpi=120)
    plt.close(fig)
    P.note(f"{model}: {out / 'report' / 'capacita.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=["jr", "wc"], default=["jr", "wc"])
    ap.add_argument("--penalty", type=float, default=0.05, help="uguale per JR e WC")
    ap.add_argument("--zones", type=int, default=5)
    ap.add_argument("--points", type=int, default=512)
    ap.add_argument("--iter", type=int, default=1500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, default=FIT, help="cartella dei risultati (per le prove brevi)")
    a = ap.parse_args()
    root = a.out.resolve()
    for model in a.models:
        versions.keep(root / f"capacita_{model}", move=not a.resume)
    os.environ["VERSIONI_OFF"] = "1"
    anat = load_real_anatomy(ROOT / "data/external")
    n_fit = len(a.models) * len(OBJECTIVES) * len(DATA) * a.zones
    P.open("capacita'", n_fit, root / "capacita_progresso.json")
    for model in a.models:
        P.part(f"modello {model}")
        capacity(model, a, anat, root)
    P.close()


if __name__ == "__main__":
    main()
