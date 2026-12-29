"""Milestone 2 su DATI SINTETICI: rete -> EEG simulato -> feature -> fit lineare -> recovery -> diagnosi.

Uso (dalla radice):
    python scripts/03_synthetic_pipeline.py --n 12 --T 120
Non usa dati veri: se esistono i file in data/external/ non li carica (serve a verificare il CODICE, non a trarre
conclusioni). Scrive results/sintetico/report/pipeline_sintetica.md e results/sintetico/figure/pipeline_sintetica_<modello>.png.

Passi per ciascun modello (wc, jr):
 1. anatomia sintetica, rete con parametri "veri" (G, drive, time_scale) e guadagno/fondo noti;
 2. simulazione NON lineare con ritardi (simulate.py) -> EEG = L x -> log-PSD per canale (features.py);
 3. confronto con lo spettro analitico del ramo lineare (linear_spectra.py) agli stessi parametri;
 4. fit lineare del log-PSD (fitting.py) partendo senza conoscere i parametri veri (x0 perturbato solo per velocita'),
    tabella vero/stimato, regime, quota di potenza del fondo;
 5. diagnosi: regime (Nyquist, smorzamento), picco con G=0 compensato / rete / senza ritardi (diagnostics.py).
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.progress import P  # noqa: E402
from src import diagnostics as dg, features, fitting, observation  # noqa: E402
from src.fitting import FitSpec, fit_group  # noqa: E402
from src.linear_spectra import regional_cross_spectrum  # noqa: E402
from src.simulate import simulate_network  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402
from src import versions  # noqa: E402

TRUTH = {"wc": dict(G=0.15, drive=1.8, time_scale=0.3, sigma_sim=2e-3),
         "jr": dict(G=10.0, drive=400.0, time_scale=0.9, sigma_sim=0.5)}
FREQS = np.arange(2.0, 30.1, 1.0)


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="numero di regioni sintetiche")
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--T", type=float, default=120.0, help="durata simulata (s)")
    ap.add_argument("--seed", type=int, default=69)
    ap.add_argument("--models", default="wc,jr")
    a = ap.parse_args()
    versions.keep(ROOT / "results/sintetico")
    for d in ("figure", "report"):
        (ROOT / "results/sintetico" / d).mkdir(parents=True, exist_ok=True)

    an = synthetic_anatomy(n=a.n, n_channels=a.channels, seed=a.seed)
    lines = [f"# Pipeline sintetica (n={a.n} regioni, {a.channels} canali, T={a.T:.0f} s, seed={a.seed})", "",
             "Dati SINTETICI: verifica del codice, nessuna conclusione scientifica.", ""]
    P.open("pipeline sintetica", 2 * len(a.models.split(",")), two_lines=False)
    for model in a.models.split(","):
        t0 = time.time()
        tr = TRUTH[model]
        spec = FitSpec(model=model, anatomy=an, freqs=FREQS)
        net = spec.make_network(tr["G"], tr["drive"], tr["time_scale"])
        net.sigma = tr["sigma_sim"]
        gain_true = 1.0
        # --- 2. simulazione non lineare -> EEG -> feature
        with P.fit(f"{model.upper()}: simulazione", timed=False):
            res = simulate_network(net, T=a.T, dt=5e-4, burn=3.0, decim=2, seed=a.seed)
        fs = res["fs"]
        eeg = gain_true * an.L @ res["x"]
        f, lp = features.log_psd(eeg, fs, nperseg=int(4 * fs), band=(2.0, 30.0))
        tgt = np.stack([np.interp(FREQS, f, lp[:, c]) for c in range(lp.shape[1])], axis=1)
        # --- 3. spettro lineare ai parametri veri
        S_x = regional_cross_spectrum(net, FREQS)
        lin = np.log(observation.sensor_psd(S_x, an.L, gain_true, 0.0))
        corr = float(np.corrcoef(lin.ravel(), tgt.ravel())[0, 1])
        # --- 4. fit
        x0 = np.array([tr["G"], tr["drive"], tr["time_scale"]]) * 1.2
        spec_fit = FitSpec(model=model, anatomy=an, freqs=FREQS)
        with P.fit(f"{model.upper()}: fit"):
            fit = fit_group(spec_fit, tgt, seed=a.seed, maxiter=30, popsize=8, x0=x0)
        # --- 5. diagnosi sulla rete VERA (parametri veri) e su quella fittata
        reg_true = dg.classify_regime(net)
        base = spec.make_network(fit.theta["G"], fit.theta["drive"], fit.theta["time_scale"])
        reg_fit = fit.regime
        pk_full = dg.peak_frequency_of(base, FREQS)
        pk_g0 = dg.peak_frequency_of(dg.compensated_g0(base), FREQS)
        nd = replace(base, delay_scale=0.0)
        nd._fp = None
        pk_nd = dg.peak_frequency_of(nd, FREQS)
        origin = dg.classify_alpha_origin(pk_g0, pk_full, pk_nd)
        lines += [f"## {model.upper()}", "",
                  f"- correlazione log-PSD lineare vs simulazione non lineare ai parametri veri: {corr:.3f}",
                  f"- regime (rete vera): {reg_true.label}; smorzamento a ritardo nullo {reg_true.zero_delay_damping:.3f}",
                  f"- fit: loss {fit.loss:.2e}, {fit.n_eval} valutazioni, tempo {time.time() - t0:.0f} s, "
                  f"quota di potenza del fondo {fit.floor_share:.2f}",
                  f"- regime (rete fittata): {reg_fit.label if reg_fit else 'n/d'}",
                  f"- picco della PSD media: G=0 compensato {pk_g0:.1f} Hz, rete {pk_full:.1f} Hz, senza ritardi {pk_nd:.1f} Hz "
                  f"-> {origin}", ""]
        rows = [dict(parametro=k, vero=f"{tr[k]:.4g}", stimato=f"{fit.theta[k]:.4g}") for k in ("G", "drive", "time_scale")]
        rows.append(dict(parametro="gain", vero=f"{gain_true:.4g}", stimato=f"{fit.gain:.4g}"))
        lines += [md_table(rows, ["parametro", "vero", "stimato"]), ""]
        # --- figura
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for c in range(tgt.shape[1]):
            ax[0].plot(FREQS, tgt[:, c], color="#9fb6d1", lw=0.8)
            ax[0].plot(FREQS, lin[:, c], color="#c2410c", lw=0.8, ls="--")
        ax[0].set_title(f"{model.upper()}: simulato non lineare (blu) vs lineare analitico (arancio)")
        ax[0].set_xlabel("Hz"); ax[0].set_ylabel("log PSD")
        for c in range(tgt.shape[1]):
            ax[1].plot(FREQS, tgt[:, c], color="#9fb6d1", lw=0.8)
            ax[1].plot(FREQS, fit.model_log_psd[:, c], color="#1f5fa6", lw=0.8, ls="--")
        ax[1].set_title("dati sintetici (azzurro) vs fit (blu tratteggiato)")
        ax[1].set_xlabel("Hz")
        fig.tight_layout()
        fig.savefig(ROOT / f"results/sintetico/figure/pipeline_sintetica_{model}.png", dpi=130)
        plt.close(fig)
    P.close()
    (ROOT / "results/sintetico/report/pipeline_sintetica.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
