"""La formula lineare vale dove e' finito il fit? Confronto Dati (D), Formula (F), Simulazione (S).

Uso (dopo 06_fit_baseline.py):
    python scripts/10_formula_vs_simulation.py lemon_wc_E_wc_slow lemon_wc_E_wc_fast lemon_jr --workers 3

Senza rifittare, con i parametri, il guadagno e il fondo trovati dal fit:
  - D = spettro dei dati (bersaglio del fit);  F = spettro della formula (quello fittato);
  - S = spettro della rete NON lineare simulata, visto dagli stessi elettrodi e tagliato in pezzi da 2 s come i dati,
    a diversi livelli di rumore (la formula vale per rumore piccolo: si guarda da quale livello si rompe).
  - F-S (non usa i dati): la formula e' giusta li'?   S-D: il modello vero somiglia ai dati?   F-D: errore del fit.
Soglia proposta (memory/teorica.md, 2026-12-28): la formula va bene se F-S < 1/10 di F-D.
Riporta anche la sincronia (coerenza immaginaria) a tutte le frequenze per D, F, S, quanta parte dei limiti e' stabile
e quanto il minimo e' lontano da un cambio di stato (esplorazione di 06).
Scrive results/fit/<nome_run>/{tabelle,report,figure}/formula_vs_simulazione.*
"""
import argparse
import itertools
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import connectivity, features, fitting, lemon, observation, pipeline  # noqa: E402
from src import versions  # noqa: E402
from src.config import fitspec_from_config  # noqa: E402
from src.linear_spectra import regional_cross_spectrum  # noqa: E402
from src.progress import P  # noqa: E402
from src.simulate import simulate_network  # noqa: E402
from src.synthetic import load_real_anatomy, synthetic_anatomy  # noqa: E402

FLUCTUATION = {"wc": 0.004, "jr": 0.15}          # ampiezza regionale a livello 1 (come in 02_single_node): E, oppure mV
DT, FS = 5e-4, 250.0                             # passo di integrazione; frequenza dei dati


def loss(a, b, w):
    return float((w[:, None] * (a - b) ** 2).sum() / a.shape[1])


def simulate_job(job):
    """Una simulazione: rete -> EEG agli elettrodi -> pezzi da 2 s -> spettro e cross-spettro sulla griglia del fit."""
    net, L, freqs, sigma, T, seed = job
    net = replace(net, sigma=sigma)
    try:
        sim = simulate_network(net, T=T, dt=DT, burn=5.0, decim=int(round(1 / (DT * FS))), seed=seed)
    except FloatingPointError:
        return None
    eeg = L @ (sim["x"] - sim["x"].mean(axis=1, keepdims=True))
    n = int(round(lemon.EPOCH_S * FS))
    E = eeg[:, : eeg.shape[1] // n * n].reshape(eeg.shape[0], -1, n).transpose(1, 0, 2)

    def spectrum(part):
        f, S = features.epochs_cross_spectrum(part, FS)
        idx = [int(np.argmin(np.abs(f - g))) for g in freqs]
        return S[idx]

    h = len(E) // 2
    return dict(S=spectrum(E), A=spectrum(E[:h]), B=spectrum(E[h:]))


def is_stable(job):
    spec, target, theta = job
    return fitting.predict_psd_dyn(spec, *theta)[0] is not None


def sigma_unit(net, target):
    """Il rumore che, secondo la formula, da' fluttuazioni regionali di ampiezza `target`."""
    f = np.arange(0.25, 100.0, 0.25)
    S = regional_cross_spectrum(replace(net, sigma=1.0), f)
    var = np.real(np.einsum("fii->i", S)) * 0.25
    return float(target / np.sqrt(var.mean()))


def check(run: Path, a):
    s, arr = pipeline.load_run(run / "grezzi")
    if s.get("error"):
        print(f"{run.name}: {s['error']}, salto")
        return
    an = load_real_anatomy(ROOT / "data/external") if s["source"] == "lemon" else synthetic_anatomy(
        n=s["n_regions"], n_channels=s["n_channels"], seed=s["seed"])
    freqs, D, F = arr["freqs"], arr["target_log"], arr["model_log"]
    node_kw = {"observe": s["observe"]} if s["model"] == "wc" else {}
    spec = fitspec_from_config(s["model"], an, variant=s.get("args", {}).get("variant"), node_kw=node_kw, freqs=freqs,
                               bounds_preset=s["bounds_preset"], window_s=lemon.EPOCH_S if s["source"] == "lemon" else 4.0)
    th = s["theta"]
    theta = (th["G"], th["drive"], th["time_scale"], th.get("gamma", 0.0))
    net = spec.make_network(*theta)
    w, g, b, L = spec.weights, s["gain"], s["floor"], an.L
    n_ch = L.shape[0]
    Pavg = observation.average_reference_matrix(n_ch)

    # F ricalcolata: deve coincidere con quella salvata (stesso codice, stessi parametri)
    p, _ = fitting.predict_psd_dyn(spec, *theta)
    if p is None:
        print(f"{run.name}: la soluzione salvata risulta instabile, salto")
        return
    F_again = np.log(g ** 2 * p + b * (1 - 1 / n_ch))
    if np.abs(F_again - F).max() > 1e-3:
        print(f"ATTENZIONE {run.name}: la formula ricalcolata differisce da quella salvata (il codice e' cambiato dopo il fit?)")

    grid = list(itertools.product(*[np.linspace(lo, hi, a.grid) for lo, hi in fitting.spec_bounds(spec)[:3]])) if a.grid else []
    P.open(f"formula/simulazione {run.name}", 1 + bool(grid), run / "progresso.json")
    base = sigma_unit(net, FLUCTUATION[s["model"]])
    jobs = [(net, L, freqs, base * lev, a.sim_T, a.seed) for lev in a.levels]
    with P.fit(f"simulazioni ({len(jobs)} livelli di rumore, {a.sim_T:.0f} s l'una)", timed=False):
        sims = fitting.parallel_map(simulate_job, jobs, a.workers, on_done=lambda i, n: P.frac(i / n))
    stable = []
    if grid:
        fast = replace(spec, window_s=None)
        with P.fit("zona stabile", timed=False):
            stable = fitting.parallel_map(is_stable, [(fast, D, t) for t in grid], a.workers,
                                          on_done=lambda i, n: P.frac(i / n))
    P.close()

    def sensors(S_sim, sigma):
        """Cross-spettro simulato con lo stesso guadagno e fondo del fit (sigma=1 nella formula)."""
        return g ** 2 * S_sim / sigma ** 2 + b * Pavg[None]

    def log_psd(S):
        return np.log(np.real(np.einsum("fcc->fc", S)))

    def imcoh(S):
        ic = features.abs_imag_coherence(S)
        ic[:, np.arange(n_ch), np.arange(n_ch)] = 0.0
        return ic

    ceiling = float(np.mean(arr["spectrum_ceiling_losses"])) if "spectrum_ceiling_losses" in arr else float("nan")
    f_d = loss(F, D, w)
    floor_share = float(np.median(b * (1 - 1 / n_ch) / np.exp(F)))
    rows, results = [], []
    for lev, job, r in zip(a.levels, jobs, sims):
        if r is None:
            rows.append(dict(livello_rumore=lev, sigma=job[3], esito="la simulazione diverge"))
            results.append(None)
            continue
        S = log_psd(sensors(r["S"], job[3]))
        noise = loss(log_psd(sensors(r["A"], job[3])), log_psd(sensors(r["B"], job[3])), w) / 4   # rumore di stima di S
        f_s = loss(F, S, w)
        ic = imcoh(sensors(r["S"], job[3]))
        rows.append(dict(livello_rumore=lev, sigma=job[3], F_S=f_s, S_D=loss(S, D, w), F_D=f_d, rumore_simulazione=noise,
                         F_S_su_F_D=f_s / f_d, esito="formula valida" if f_s < f_d / 10 else
                         "non distinguibile dal rumore: allunga --sim-T" if f_s < 2 * noise else "formula NON valida qui"))
        results.append(dict(S=S, ic=ic))
    table = pd.DataFrame(rows)

    for d in ("tabelle", "report", "figure"):
        (run / d).mkdir(parents=True, exist_ok=True)
    table.to_csv(run / "tabelle" / "formula_vs_simulazione.csv", index=False)

    ref = min((i for i, r in enumerate(results) if r), key=lambda i: abs(np.log(a.levels[i])), default=None)
    lines = [f"# Formula contro simulazione, run {run.name}", "",
             f"- parametri: G {theta[0]:.4g}, spinta {theta[1]:.4g}, velocita' {theta[2]:.4g}; guadagno {g:.4g}, fondo {b:.4g}",
             f"- quota dello spettro F spiegata dal fondo di misura (mediana): {100 * floor_share:.0f}%"
             + ("  ATTENZIONE: il fondo spiega quasi tutto, quindi F-S piccolo non dice niente sulla formula" if floor_share > 0.8 else ""),
             f"- errore del fit F-D: {f_d:.4g}; differenza tra due meta' dei soggetti (tetto): {ceiling:.4g}",
             f"- simulazioni di {a.sim_T:.0f} s; livello 1 = fluttuazione regionale {FLUCTUATION[s['model']]:g}", "",
             "| livello | F-S | S-D | F-S / F-D | rumore di stima | esito |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['livello_rumore']:g} | " + (f"{r['F_S']:.4g} | {r['S_D']:.4g} | {r['F_S_su_F_D']:.3g} | {r['rumore_simulazione']:.2g}"
                                                        if "F_S" in r else "- | - | - | -") + f" | {r['esito']} |")
    r_fd = r_sd = r_fs = None
    if ref is not None and "conn_model_freq" in arr:
        data_ic, model_ic = arr["conn_data_freq"], arr["conn_model_freq"]
        r_fd = connectivity.similarity_by_freq(data_ic, model_ic)
        r_sd = connectivity.similarity_by_freq(data_ic, results[ref]["ic"])
        r_fs = connectivity.similarity_by_freq(model_ic, results[ref]["ic"])
        lines += ["", f"## Sincronia (correlazione tra coppie di elettrodi, mediana sulle frequenze, livello {a.levels[ref]:g})",
                  f"- formula contro dati {np.nanmedian(r_fd):.2f}; simulazione contro dati {np.nanmedian(r_sd):.2f}; "
                  f"formula contro simulazione {np.nanmedian(r_fs):.2f}"]
        pd.DataFrame(dict(freq=freqs, formula_dati=r_fd, simulazione_dati=r_sd, formula_simulazione=r_fs)).to_csv(
            run / "tabelle" / "formula_vs_simulazione_sincronia.csv", index=False)
    if grid:
        lines += ["", "## Zona stabile", f"- {100 * np.mean(stable):.0f}% dei limiti e' stabile ({len(grid)} punti di griglia)"]
    if s.get("limits"):
        lines += ["", "## Distanza da un cambio di stato (esplorazione del fit)",
                  "| parametro | verso | cosa succede | ultimo valore uguale | primo valore diverso |", "| --- | --- | --- | --- | --- |"]
        for r in s["limits"]:
            lines.append(f"| {r['parametro']} | {r['verso']} | {r['tipo']} | {r['ultimo_valore_stesso_stato']} | {r['primo_valore_stato_diverso']} |")
    (run / "report" / "formula_vs_simulazione.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(2, 3, figsize=(16, 9), facecolor="white", gridspec_kw=dict(hspace=0.35, wspace=0.28))
    colors = dict(D="#1f2933", F="#1f5fa6", S="#c2410c")
    names = list(arr["ch_names"]) if "ch_names" in arr else []
    groups = [("A  Elettrodi posteriori", ("O1", "Oz", "O2")), ("B  Elettrodi frontali", ("F3", "Fz", "F4"))]
    for axis, (title, chans) in zip(ax[0, :2], groups):
        idx = [names.index(c) for c in chans if c in names] or list(range(n_ch))
        for label, key, y in (("D dati", "D", D), ("F formula", "F", F),
                              ("S simulazione", "S", results[ref]["S"] if ref is not None else None)):
            if y is not None:
                axis.semilogy(freqs, np.exp(y[:, idx]).mean(1), color=colors[key], lw=2, label=label)
        axis.set_title(title, loc="left"); axis.set_xlabel("frequenza (Hz)"); axis.set_ylabel("potenza"); axis.legend(frameon=False)
    for label, lev_res, lev in zip([f"livello {v:g}" for v in a.levels], results, a.levels):
        if lev_res:
            ax[0, 2].semilogy(freqs, ((F - lev_res["S"]) ** 2).mean(1), lw=1.8, label=label)
    ax[0, 2].semilogy(freqs, ((F - D) ** 2).mean(1), color="#1f2933", ls="--", label="errore del fit F-D")
    ax[0, 2].set_title("C  Dove formula e simulazione si separano", loc="left"); ax[0, 2].set_xlabel("frequenza (Hz)")
    ax[0, 2].set_ylabel("differenza al quadrato (log-spettro)"); ax[0, 2].legend(frameon=False, fontsize=9)
    ok = [(r["livello_rumore"], r["F_S"]) for r in rows if "F_S" in r]
    if ok:
        ax[1, 0].loglog(*zip(*ok), "o-", color=colors["S"], label="F-S")
        ax[1, 0].axhline(f_d / 10, color="#1f2933", ls="--", label="soglia: 1/10 di F-D")
        ax[1, 0].legend(frameon=False)
    ax[1, 0].set_xticks(a.levels, [f"{v:g}" for v in a.levels])
    ax[1, 0].minorticks_off()
    ax[1, 0].set_title("D  Con quanto rumore la formula regge", loc="left"); ax[1, 0].set_xlabel("livello di rumore")
    if r_fd is not None:
        for label, y, col in (("formula contro dati", r_fd, colors["F"]), ("simulazione contro dati", r_sd, colors["S"]),
                              ("formula contro simulazione", r_fs, "#2f7d5b")):
            ax[1, 1].plot(freqs, y, color=col, lw=1.8, label=label)
        ax[1, 1].legend(frameon=False, fontsize=9)
    ax[1, 1].set_title("E  Sincronia tra elettrodi", loc="left"); ax[1, 1].set_xlabel("frequenza (Hz)"); ax[1, 1].set_ylabel("correlazione")
    if grid:
        frac = np.asarray(stable, float).reshape(a.grid, a.grid, a.grid).mean(axis=2)
        (g0, g1), (p0, p1) = fitting.spec_bounds(spec)[:2]
        im = ax[1, 2].imshow(frac.T, origin="lower", aspect="auto", extent=(g0, g1, p0, p1), cmap="Greens", vmin=0, vmax=1)
        ax[1, 2].plot(theta[0], theta[1], "x", color="#c2410c", ms=11, mew=3)
        fig.colorbar(im, ax=ax[1, 2], label="quota di velocita' stabili")
    ax[1, 2].set_title("F  Dove la rete e' stabile (x = fit)", loc="left"); ax[1, 2].set_xlabel("G"); ax[1, 2].set_ylabel("spinta")
    for axis in ax.ravel()[:5]:
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "Come leggerla: se S (arancio) si sovrappone a F (blu) la formula descrive il modello; in D i punti sotto la linea tratteggiata "
                         "vanno bene. Il confronto con D (nero) dice invece quanto il modello somiglia ai dati.", fontsize=9)
    fig.savefig(run / "figure" / "formula_vs_simulazione.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="nomi in results/fit/ (o percorsi di cartelle di run)")
    ap.add_argument("--sim-T", type=float, default=2000.0, help="durata di ogni simulazione (s)")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.3, 1.0, 3.0], help="livelli di rumore (1 = riferimento)")
    ap.add_argument("--grid", type=int, default=8, help="punti per parametro nella griglia di stabilita' (0 = salta)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=69)
    a = ap.parse_args()
    for name in a.runs:
        run = Path(name) if Path(name).is_dir() else ROOT / "results/fit" / name
        if not (run / "grezzi" / "summary.json").exists():
            print(f"{name}: nessun risultato in {run}, salto")
            continue
        versions.keep(run)
        check(run, a)


if __name__ == "__main__":
    main()
