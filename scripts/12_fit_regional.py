"""Fit per regione (spinta, scala temporale, rumore) su spettro E sincronia, con soggetti tenuti fuori. Stessa pipeline
per i due nodi: --model jr | wc_fast | wc_slow (il nome WC dice da quale fit a 3 parametri si parte).

Uso:
    python scripts/12_fit_regional.py --model jr
    python scripts/12_fit_regional.py --model wc_fast --synthetic     # dati finti: i valori si ritrovano?
    python scripts/12_fit_regional.py --model jr --global-only        # confronto: parametri uguali ovunque
Scrive results/fit/<nome>/. Avvisi ed errori: results/log/avvisi.log.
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
from src import versions  # noqa: E402
from src.progress import P  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.synthetic import load_real_anatomy  # noqa: E402

BANDS = [("delta 2-3", 2, 3), ("theta 4-7", 4, 7), ("alfa 8-13", 8, 13), ("beta 14-30", 14, 30), ("tutto 2-30", 2, 30)]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else float("nan")


def band_table(freqs, lp, ic, ic0, ic_ver, ic0_ver, tlp, tic, vlp, vic):
    pr = np.triu(np.ones((lp.shape[1], lp.shape[1]), bool), 1)           # tutte le coppie di canali
    rows = []
    for name, lo, hi in BANDS:
        m = (freqs >= lo) & (freqs <= hi)
        row = dict(banda=name)
        for tag, mod, mod0, dlp, dic in (("fit", ic, ic0, tlp, tic), ("verifica", ic_ver, ic0_ver, vlp, vic)):
            row[f"spettro_{tag}"] = float(np.exp(np.sqrt(np.mean((lp[m] - dlp[m]) ** 2))))
            row[f"sincronia_r_{tag}"] = corr(mod[m].mean(0)[pr], dic[m].mean(0)[pr])
            row[f"r_solo_stima_{tag}"] = corr(mod0[m].mean(0)[pr], dic[m].mean(0)[pr])
            row[f"sincronia_forza_{tag}"] = float(mod[m].mean(0)[pr].mean() / dic[m].mean(0)[pr].mean())
            row[f"forza_solo_stima_{tag}"] = float(mod0[m].mean(0)[pr].mean() / dic[m].mean(0)[pr].mean())
        # tetto: quanto si somigliano tra loro le due meta' dei DATI
        row["spettro_tetto"] = float(np.exp(np.sqrt(np.mean((tlp[m] - vlp[m]) ** 2))))
        row["sincronia_r_tetto"] = corr(tic[m].mean(0)[pr], vic[m].mean(0)[pr])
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


def figure(path, freqs, hist, tlp, tic, vlp, vic, start, end, vals, anat):
    fig, ax = plt.subplots(3, 3, figsize=(16, 13), constrained_layout=True)
    pr = np.triu(np.ones((tic.shape[1], tic.shape[1]), bool), 1)
    for a, data_lp, title in ((ax[0, 0], tlp, "A  Spettro, soggetti del fit"), (ax[0, 1], vlp, "B  Spettro, soggetti di verifica")):
        for lp, lab, col in ((data_lp, "dati", "k"), (start[0], "partenza (3 parametri)", "#9aa1ad"), (end[0], "per regione", "#c4420f")):
            a.semilogy(freqs, np.exp(lp).mean(1), color=col, label=lab, lw=2)
        a.set_title(title, loc="left")
        a.set_xlabel("Hz")
        a.legend(frameon=False)
    if len(hist):
        ax[0, 2].semilogy(hist[:, 1] / hist[0, 1], label="spettro")
        ax[0, 2].semilogy(hist[:, 2] / hist[0, 2], label="sincronia")
    ax[0, 2].set_title("C  Errore durante il fit (1 = partenza)", loc="left")
    ax[0, 2].legend(frameon=False)
    for a, data_ic, title in ((ax[1, 0], tic, "D  Forza della sincronia, soggetti del fit"), (ax[1, 1], vic, "E  Forza della sincronia, soggetti di verifica")):
        for ic, lab, col in ((data_ic, "dati", "k"), (start[1], "partenza", "#9aa1ad"), (end[1], "per regione", "#c4420f")):
            a.plot(freqs, ic[:, pr].mean(1), color=col, label=lab, lw=2)
        a.set_title(title, loc="left")
        a.set_xlabel("Hz")
        a.legend(frameon=False)
    for ic, lab, col in ((start[1], "partenza", "#9aa1ad"), (end[1], "per regione", "#c4420f")):
        ax[1, 2].plot(freqs, [corr(ic[i][pr], vic[i][pr]) for i in range(len(freqs))], color=col, label=lab, lw=2)
    ax[1, 2].set_title("F  Mappa della sincronia: correlazione (verifica)", loc="left")
    ax[1, 2].set_xlabel("Hz")
    ax[1, 2].legend(frameon=False)
    y = anat.centroids[:, 1]
    for a, k, title in zip(ax[2], regional.PARAMS, ("G  Spinta per regione", "H  Scala temporale per regione", "I  Ampiezza del rumore per regione")):
        sc = a.scatter(y, vals[k], c=anat.h, cmap="coolwarm", s=25)
        a.set_title(title, loc="left")
        a.set_xlabel("posizione dietro (sinistra) - davanti (destra), mm")
    fig.colorbar(sc, ax=ax[2, 2], label="gradiente (basso = sensoriale)")
    fig.suptitle("Come leggerla: in A, B, D, E l'arancio deve avvicinarsi al nero. B, E, F sono la verifica su soggetti mai visti dal fit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["jr", "wc", "wc_fast", "wc_slow"], default="jr")
    ap.add_argument("--no-bar", action="store_true", help="niente barra (la tiene chi lancia)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--global-only", action="store_true")
    ap.add_argument("--iter", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--w-sync", type=float, default=1.0)
    ap.add_argument("--penalty", type=float, default=0.05)
    ap.add_argument("--w-spec", type=float, default=1.0, help="0 = fit della sola sincronia")
    ap.add_argument("--target", default=None, help="npz con un bersaglio finto gia' pronto (vedi 14_capacity.py)")
    ap.add_argument("--start-drive", type=float, default=None, help="default: quello del fit a 3 parametri")
    ap.add_argument("--start", type=float, nargs=5, default=None, metavar=("G", "SPINTA", "SCALA", "GUADAGNO", "FONDO"),
                    help="punto di partenza esplicito (default: fit a 3 parametri)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=69)
    ap.add_argument("--jitter", type=int, default=0, help="se > 0: seme di un punto di partenza con valori regionali a caso")
    a = ap.parse_args()
    kind = "sintetico" if a.synthetic else "lemon"
    name = a.name or f"{kind}_{a.model}_{'globale' if a.global_only else 'regionale'}"
    out = ROOT / "results/fit" / name
    versions.keep(out)

    anat = load_real_anatomy(ROOT / "data/external")
    z = np.load(ROOT / "data/processed/lemon_ec_features.npz", allow_pickle=True)
    ch = [str(c) for c in z["ch_names"]]
    if ch != list(anat.channel_names):
        raise SystemExit("l'ordine dei canali dei dati non coincide con quello del leadfield")
    freqs = np.asarray(z["freqs"], float)
    (tlp, tic, ne_fit), (vlp, vic, ne_ver) = regional.subject_split(z)      # meta' soggetti per il fit, meta' per la verifica
    run = dict(jr="lemon_jr", wc="lemon_wc_E_wc_fast", wc_fast="lemon_wc_E_wc_fast", wc_slow="lemon_wc_E_wc_slow")[a.model]
    base = json.load(open(ROOT / "results/fit" / run / "grezzi/summary.json"))
    th = base["theta"]
    if a.start:
        th, base = dict(zip(("G", "drive", "time_scale"), a.start[:3])), dict(gain=a.start[3], floor=a.start[4])
    drive0 = a.start_drive or th["drive"]

    Cn, _ = normalize_connectome(anat.C, "mean_strength")
    model = regional.MODELS[a.model.split("_")[0]](Cn, anat.D, anat.L, freqs, n_epochs=ne_fit, device=a.device)
    model.init_fixed_point(th["G"], drive0, th["time_scale"])
    new = lambda: regional.Params(anat.n, th["G"], drive0, th["time_scale"], base["gain"], base["floor"],
                                  device=a.device, regional=not a.global_only)
    params = new()
    train = np.arange(len(ch))                                            # nel fit entrano tutti gli elettrodi
    weights = features.fit_weights(freqs)

    truth = None
    if a.target:                                            # bersaglio finto preparato da fuori: stesso per tutte le partenze
        t = np.load(a.target)
        tlp, tic, vlp, vic = t["tlp"], t["tic"], t["vlp"], t["vic"]
        truth = {k: t[f"true_{k}"] for k in regional.PARAMS}
    elif a.synthetic:
        rng = np.random.default_rng(a.seed)
        true = new()
        with torch.no_grad():
            for k, v in true.dev.items():
                v += torch.as_tensor(rng.normal(0, regional.PRIOR_SD[k] / 3, anat.n), device=a.device)
            G, drive, ts, _ = true.physical()
            v0 = model.v_last.clone()
            tlp, tic = evaluate(model, true)
            vlp, vic, ne_ver = tlp, tic, ne_fit                  # dati finti: non ci sono soggetti da separare
            if not model.stable(float(G), drive.cpu().numpy(), ts.cpu().numpy()):
                raise SystemExit("i parametri finti sono instabili: cambiare --seed")
            model.v_last = v0
        truth = values(true)[1]

    if a.jitter:                                     # altro punto di partenza (la tabella "partenza" diventa questo)
        rng = np.random.default_rng(a.jitter)
        with torch.no_grad():
            for k, v in params.dev.items():
                v += torch.as_tensor(rng.normal(0, regional.PRIOR_SD[k] / 3, anat.n), device=a.device)
    start = evaluate(model, params)
    start_bias = evaluate(model, params, only_bias=True)[1]
    t0 = time.time()

    def fit_with(callback):
        return regional.fit(model, params, tlp, tic, weights, train, n_iter=a.iter, lr=a.lr, w_sync=a.w_sync,
                            lam=a.penalty, callback=callback, w_spec=a.w_spec)

    if a.no_bar:
        res = fit_with(None)
    else:
        out.mkdir(parents=True, exist_ok=True)
        P.open(name, 1, out / "progresso.json", two_lines=False)
        with P.fit("fit per regione"):
            def callback(i, n, last, reverts):
                if i % 10 == 0 or i == n:
                    P.frac(i / n)
            res = fit_with(callback)
    end = evaluate(model, params)
    G, vals = values(params)

    end_bias = evaluate(model, params, only_bias=True)[1]
    model.set_epochs(ne_ver)                          # stesso modello, visto con le epoche dei soggetti di verifica
    end_ver, end_ver_bias = evaluate(model, params)[1], evaluate(model, params, only_bias=True)[1]
    start_ver, start_ver_bias = start[1], start_bias      # per la partenza la differenza di epoche e' trascurabile
    tables = {"partenza": band_table(freqs, *start, start_bias, start_ver, start_ver_bias, tlp, tic, vlp, vic),
              "fine": band_table(freqs, *end, end_bias, end_ver, end_ver_bias, tlp, tic, vlp, vic)}
    lines = [f"# Fit {a.model} {'con parametri uguali ovunque' if a.global_only else 'per regione'}: {name}", "",
             f"- {a.iter} passi, peso spettro {a.w_spec}, peso sincronia {a.w_sync}, penalita' {a.penalty}, ritorni indietro per instabilita' {res['reverts']}, "
             f"durata {(time.time() - t0) / 60:.0f} min",
             f"- G {G:.1f}; spinta {vals['drive'].min():.0f}-{vals['drive'].max():.0f}; scala temporale "
             f"{vals['time_scale'].min():.2f}-{vals['time_scale'].max():.2f}; rumore {vals['sigma'].min():.2f}-{vals['sigma'].max():.2f}",
             f"- soggetti: {len(ne_fit)} per il fit, {len(ne_ver)} per la verifica (divisione fissa); tutti i {len(ch)} elettrodi", "",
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
             target_ic=tic, verify_log=vlp, verify_ic=vic, freqs=freqs, **vals, **({f"true_{k}": v for k, v in truth.items()} if truth else {}))
    json.dump(dict(G=G, args=vars(a), reverts=res["reverts"], tables=tables,
                   loss=float(a.w_spec * res["history"][-1, 1] / regional.SCALE[0] + a.w_sync * res["history"][-1, 2] / regional.SCALE[1]) if len(res["history"]) else 1e12), open(out / "grezzi" / "summary.json", "w"), indent=1)
    figure(out / "figure" / "regionale.png", freqs, res["history"], tlp, tic, vlp, vic, start, end, vals, anat)
    print("\n".join(lines))
    print("\nfigura:", out / "figure" / "regionale.png")


if __name__ == "__main__":
    main()
