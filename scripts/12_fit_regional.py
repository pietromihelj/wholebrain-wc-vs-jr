"""Fit JR con spinta, scala temporale e rumore PER REGIONE, su spettro E sincronia, con canali tenuti fuori.

Uso:
    python scripts/12_fit_regional.py --synthetic          # dati finti dal modello stesso: i valori si ritrovano?
    python scripts/12_fit_regional.py                      # LEMON
    python scripts/12_fit_regional.py --global-only        # confronto: stessi dati ed errore, parametri uguali ovunque
Parte dai parametri del fit JR a 3 parametri (results/fit/lemon_jr). Scrive results/fit/<nome>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features, regional  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.synthetic import load_real_anatomy  # noqa: E402

BANDS = [("delta 2-3", 2, 3), ("theta 4-7", 4, 7), ("alfa 8-13", 8, 13), ("beta 14-30", 14, 30), ("tutto 2-30", 2, 30)]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan")


def band_table(freqs, lp, ic, ic0, tlp, tic, train, test):
    tr_pairs, te_pairs = regional.pair_masks(lp.shape[1], train)
    rows = []
    for name, lo, hi in BANDS:
        m = (freqs >= lo) & (freqs <= hi)
        row = dict(banda=name)
        for tag, ch, pr in (("fit", train, tr_pairs), ("verifica", test, te_pairs)):
            row[f"spettro_{tag}"] = float(np.exp(np.sqrt(np.mean((lp[m][:, ch] - tlp[m][:, ch]) ** 2))))
            row[f"sincronia_r_{tag}"] = corr(ic[m].mean(0)[pr], tic[m].mean(0)[pr])
            row[f"r_solo_stima_{tag}"] = corr(ic0[m].mean(0)[pr], tic[m].mean(0)[pr])
            row[f"sincronia_forza_{tag}"] = float(ic[m].mean(0)[pr].mean() / tic[m].mean(0)[pr].mean())
            row[f"forza_solo_stima_{tag}"] = float(ic0[m].mean(0)[pr].mean() / tic[m].mean(0)[pr].mean())
        rows.append(row)
    return rows


def evaluate(model, params, only_bias=False):
    with torch.no_grad():
        G, drive, ts, sigma = params.physical()
        lp, ic = model.observe(model.cross_spectrum(G, drive, ts, sigma), params.log_gain2, params.log_floor, only_bias)
    return lp.cpu().numpy(), ic.cpu().numpy()


def values(params):
    with torch.no_grad():
        G, drive, ts, sigma = (x.cpu().numpy() for x in params.physical())
    return float(G), dict(drive=drive, time_scale=ts, sigma=sigma)


def figure(path, freqs, hist, tlp, tic, start, end, train, test, vals, anat):
    fig, ax = plt.subplots(3, 3, figsize=(16, 13), constrained_layout=True)
    for a, idx, title in ((ax[0, 0], train, "A  Spettro, canali usati nel fit"), (ax[0, 1], test, "B  Spettro, canali tenuti fuori")):
        for lp, lab, col in ((tlp, "dati", "k"), (start[0], "partenza (3 parametri)", "#9aa1ad"), (end[0], "per regione", "#c4420f")):
            a.semilogy(freqs, np.exp(lp[:, idx]).mean(1), color=col, label=lab, lw=2)
        a.set_title(title, loc="left")
        a.set_xlabel("Hz")
        a.legend(frameon=False)
    if len(hist):
        ax[0, 2].semilogy(hist[:, 1] / hist[0, 1], label="spettro")
        ax[0, 2].semilogy(hist[:, 2] / hist[0, 2], label="sincronia")
    ax[0, 2].set_title("C  Errore durante il fit (1 = partenza)", loc="left")
    ax[0, 2].legend(frameon=False)
    pairs = dict(fit=regional.pair_masks(tic.shape[1], train)[0], verifica=regional.pair_masks(tic.shape[1], train)[1])
    for a, (tag, pr), title in zip(ax[1, :2], pairs.items(), ("D  Forza della sincronia, coppie di fit", "E  Forza della sincronia, coppie di verifica")):
        for ic, lab, col in ((tic, "dati", "k"), (start[1], "partenza", "#9aa1ad"), (end[1], "per regione", "#c4420f")):
            a.plot(freqs, ic[:, pr].mean(1), color=col, label=lab, lw=2)
        a.set_title(title, loc="left")
        a.set_xlabel("Hz")
        a.legend(frameon=False)
    for ic, lab, col in ((start[1], "partenza", "#9aa1ad"), (end[1], "per regione", "#c4420f")):
        ax[1, 2].plot(freqs, [corr(ic[i][pairs["verifica"]], tic[i][pairs["verifica"]]) for i in range(len(freqs))], color=col, label=lab, lw=2)
    ax[1, 2].set_title("F  Mappa della sincronia: correlazione (verifica)", loc="left")
    ax[1, 2].set_xlabel("Hz")
    ax[1, 2].legend(frameon=False)
    y = anat.centroids[:, 1]
    for a, k, title in zip(ax[2], regional.PARAMS, ("G  Spinta per regione", "H  Scala temporale per regione", "I  Ampiezza del rumore per regione")):
        sc = a.scatter(y, vals[k], c=anat.h, cmap="coolwarm", s=25)
        a.set_title(title, loc="left")
        a.set_xlabel("posizione dietro (sinistra) - davanti (destra), mm")
    fig.colorbar(sc, ax=ax[2, 2], label="gradiente (basso = sensoriale)")
    fig.suptitle("Come leggerla: in A, B, D, E l'arancio deve avvicinarsi al nero. B, E, F sono la verifica su canali mai visti dal fit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--global-only", action="store_true")
    ap.add_argument("--iter", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--w-sync", type=float, default=1.0)
    ap.add_argument("--penalty", type=float, default=0.05)
    ap.add_argument("--start-drive", type=float, default=None, help="default: quello del fit a 3 parametri")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=69)
    a = ap.parse_args()
    name = a.name or ("sintetico_regionale" if a.synthetic else "lemon_jr_globale" if a.global_only else "lemon_jr_regionale")
    out = ROOT / "results/fit" / name

    anat = load_real_anatomy(ROOT / "data/external")
    z = np.load(ROOT / "data/processed/lemon_ec_features.npz", allow_pickle=True)
    ch = [str(c) for c in z["ch_names"]]
    if ch != list(anat.channel_names):
        raise SystemExit("l'ordine dei canali dei dati non coincide con quello del leadfield")
    freqs = np.asarray(z["freqs"], float)
    tlp, tic = z["log_psd"].mean(0), z["imcoh_full"].mean(0).astype(float)
    base = json.load(open(ROOT / "results/fit/lemon_jr/grezzi/summary.json"))
    th = base["theta"]
    drive0 = a.start_drive or th["drive"]

    Cn, _ = normalize_connectome(anat.C, "mean_strength")
    model = regional.RegionalJR(Cn, anat.D, anat.L, freqs, n_epochs=z["n_epochs"], device=a.device)
    model.init_fixed_point(th["G"], drive0, th["time_scale"])
    new = lambda: regional.Params(anat.n, th["G"], drive0, th["time_scale"], base["gain"], base["floor"],
                                  device=a.device, regional=not a.global_only)
    params = new()
    train, test = regional.channel_split(len(ch))
    weights = features.fit_weights(freqs)

    truth = None
    if a.synthetic:
        rng = np.random.default_rng(a.seed)
        true = new()
        with torch.no_grad():
            for k, v in true.dev.items():
                v += torch.as_tensor(rng.normal(0, regional.PRIOR_SD[k] / 3, anat.n), device=a.device)
            G, drive, ts, _ = true.physical()
            v0 = model.v_last.clone()
            tlp, tic = evaluate(model, true)
            if not model.stable(float(G), drive.cpu().numpy(), ts.cpu().numpy()):
                raise SystemExit("i parametri finti sono instabili: cambiare --seed")
            model.v_last = v0
        truth = values(true)[1]

    start = evaluate(model, params)
    start_bias = evaluate(model, params, only_bias=True)[1]
    t0 = time.time()

    def progress(i, n, last, reverts):
        if i % 10 == 0 or i == n:
            el = time.time() - t0
            print(f"passo {i:4d}/{n}  errore spettro {last[1]:.4f}  sincronia {last[2]:.6f}  ritorni indietro {reverts}"
                  f"  restano ~{el / i * (n - i) / 60:.0f} min", flush=True)

    res = regional.fit(model, params, tlp, tic, weights, train, n_iter=a.iter, lr=a.lr, w_sync=a.w_sync,
                       lam=a.penalty, callback=progress)
    end = evaluate(model, params)
    G, vals = values(params)

    end_bias = evaluate(model, params, only_bias=True)[1]
    tables = {"partenza": band_table(freqs, *start, start_bias, tlp, tic, train, test),
              "fine": band_table(freqs, *end, end_bias, tlp, tic, train, test)}
    lines = [f"# Fit JR {'con parametri uguali ovunque' if a.global_only else 'per regione'}: {name}", "",
             f"- {a.iter} passi, peso sincronia {a.w_sync}, penalita' {a.penalty}, ritorni indietro per instabilita' {res['reverts']}, "
             f"durata {(time.time() - t0) / 60:.0f} min",
             f"- G {G:.1f}; spinta {vals['drive'].min():.0f}-{vals['drive'].max():.0f}; scala temporale "
             f"{vals['time_scale'].min():.2f}-{vals['time_scale'].max():.2f}; rumore {vals['sigma'].min():.2f}-{vals['sigma'].max():.2f}",
             f"- canali tenuti fuori ({len(test)}): {', '.join(ch[i] for i in test)}", "",
             "spettro = di quante volte si sbaglia la potenza (1 = perfetto); sincronia_r = correlazione tra mappe (1 = perfetto);",
             "sincronia_forza = forza media del modello divisa per quella dei dati (1 = giusta). Dati A contro dati B: vedi quadro_completo.",
              "solo_stima = stessi numeri per un modello SENZA sincronia vera (resta solo la distorsione da epoche finite):",
              "il modello spiega qualcosa della sincronia solo per la parte in cui supera queste colonne.", ""]
    for tag, rows in tables.items():
        cols = list(rows[0])
        lines += [f"## {tag}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(r[c] if c == "banda" else f"{r[c]:.2f}" for c in cols) + " |" for r in rows] + [""]
    if truth is not None:
        lines += ["## Recupero (dati finti senza rumore)", "", "| parametro | correlazione vero-stimato tra regioni |", "|---|---|"]
        lines += [f"| {k} | {corr(np.log(truth[k]), np.log(vals[k])):.2f} |" for k in regional.PARAMS]
    (out / "grezzi").mkdir(parents=True, exist_ok=True)
    (out / "report").mkdir(parents=True, exist_ok=True)
    (out / "report" / "regionale.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez(out / "grezzi" / "arrays.npz", history=res["history"], model_log=end[0], model_ic=end[1], target_log=tlp,
             target_ic=tic, train=train, test=test, freqs=freqs, **vals, **({f"true_{k}": v for k, v in truth.items()} if truth else {}))
    json.dump(dict(G=G, args=vars(a), reverts=res["reverts"], tables=tables), open(out / "grezzi" / "summary.json", "w"), indent=1)
    figure(out / "figure" / "regionale.png", freqs, res["history"], tlp, tic, start, end, train, test, vals, anat)
    print("\n".join(lines))
    print("\nfigura:", out / "figure" / "regionale.png")


if __name__ == "__main__":
    main()
