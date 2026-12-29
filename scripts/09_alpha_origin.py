"""Da dove viene l'alfa di un fit: dal nodo o dalla rete? (brief sez. 9)

Uso (dopo 06_fit_baseline.py):  python scripts/09_alpha_origin.py <nome_run>
Prende la soluzione fittata in results/fit/<nome_run>/grezzi/ e, SENZA rifittare:
  1. alza G da 0 al valore fittato (con G=0 il drive e' compensato per l'input medio che dava la rete);
  2. moltiplica i ritardi per 0.5 ... 1.5, e li azzera;
  3. simula la rete non lineare SENZA rumore da un punto perturbato: se l'oscillazione si spegne e' una risonanza
     sostenuta dal rumore, se resta e' un ciclo limite.
La frequenza di picco e' quella dello spettro esatto (senza la finestra dei dati), passo 0.25 Hz, tra 2 e 30 Hz.
Scrive results/fit/<nome_run>/{tabelle,report,figure}/origine_alfa.*
"""
import argparse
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
from src import diagnostics as dg, pipeline  # noqa: E402
from src import versions  # noqa: E402
from src.config import fitspec_from_config  # noqa: E402
from src.progress import P  # noqa: E402
from src.simulate import simulate_network  # noqa: E402
from src.synthetic import load_real_anatomy, synthetic_anatomy  # noqa: E402

FREQS = np.arange(2.0, 30.01, 0.25)


def peak(net) -> float:
    net._fp = None
    return dg.peak_frequency_of(net, FREQS) if dg.nyquist_unstable_count(net) == 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--sim-T", type=float, default=10.0)
    a = ap.parse_args()
    run = ROOT / "results/fit" / a.run
    versions.keep(run)
    s, _ = pipeline.load_run(run / "grezzi")
    if s.get("error"):
        sys.exit(s["error"])
    args = s.get("args", {})
    if s["source"] == "lemon":
        an = load_real_anatomy(ROOT / "data/external")
    else:
        an = synthetic_anatomy(n=s["n_regions"], n_channels=s["n_channels"], seed=s["seed"])
    node_kw = {"observe": s["observe"]} if s["model"] == "wc" else {}
    spec = fitspec_from_config(s["model"], an, variant=args.get("variant"), node_kw=node_kw, bounds_preset=s["bounds_preset"])
    th = s["theta"]
    full = spec.make_network(th["G"], th["drive"], th["time_scale"], th.get("gamma", 0.0))
    y_full, _ = full.fixed_point()
    mean_input = float((full.G * (full.Cn @ full.node.coupling_output(y_full))).mean())

    rows = []
    P.open(f"origine {a.run}", 24, run / "progresso.json", two_lines=False)

    def add(**row):
        rows.append(row)
        with P.fit("rete accesa" if row["prova"] == "G" else "ritardi"):
            pass

    for x in np.linspace(0.0, 1.0, 11):                          # G crescente, drive medio costante
        net = replace(full, G=float(x) * full.G, drive=full.drive + (1 - float(x)) * mean_input)
        add(prova="G", fattore=float(x), picco_hz=peak(net))
    for x in np.linspace(0.5, 1.5, 11):
        add(prova="ritardi", fattore=float(x), picco_hz=peak(replace(full, delay_scale=float(x) * full.delay_scale)))
    add(prova="ritardi", fattore=0.0, picco_hz=peak(replace(full, delay_scale=0.0)))
    df = pd.DataFrame(rows)

    f_full = peak(replace(full))
    f_g0 = float(df[(df.prova == "G") & (df.fattore == 0.0)].picco_hz.iloc[0])
    f_nd = float(df[(df.prova == "ritardi") & (df.fattore == 0.0)].picco_hz.iloc[0])
    if np.isfinite([f_full, f_g0, f_nd]).all():
        origin = dg.classify_alpha_origin(f_g0, f_full, f_nd)
    else:
        origin = "non classificabile: in una delle tre condizioni la rete e' instabile"

    net = replace(full)
    y0, _ = net.fixed_point()
    y0 = y0.copy()
    y0[:, 0] *= 1.02                                             # piccola spinta sulla prima variabile di ogni nodo
    with P.fit("simulazione senza rumore", timed=False):
        sim = simulate_network(net, T=a.sim_T, burn=0.0, noise=False, y0=y0)
    P.close()
    x, t = sim["x"], sim["t"]
    n = x.shape[1] // 10
    first, last = float(np.ptp(x[:, :n], axis=1).mean()), float(np.ptp(x[:, -n:], axis=1).mean())
    decays = last < 0.1 * first

    for d in ("tabelle", "report", "figure"):
        (run / d).mkdir(parents=True, exist_ok=True)
    df.to_csv(run / "tabelle" / "origine_alfa.csv", index=False)
    lines = [f"# Origine del ritmo, run {a.run}", "",
             f"- picco: rete completa {f_full:.2f} Hz, G=0 compensato {f_g0:.2f} Hz, senza ritardi {f_nd:.2f} Hz",
             f"- origine: {origin}",
             f"- senza rumore l'oscillazione {'si spegne (risonanza sostenuta dal rumore)' if decays else 'NON si spegne entro la simulazione (ciclo limite o modo molto poco smorzato)'}:"
             f" ampiezza iniziale {first:.3g}, finale {last:.3g}"]
    (run / "report" / "origine_alfa.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), facecolor="white")
    g = df[df.prova == "G"]
    ax[0].plot(g.fattore, g.picco_hz, "o-", color="#1f5fa6")
    ax[0].set_xlabel("G / G fittato (0 = senza rete)"); ax[0].set_ylabel("picco (Hz)"); ax[0].set_title("A  Accendo la rete")
    d = df[df.prova == "ritardi"].sort_values("fattore")
    ax[1].plot(d.fattore, d.picco_hz, "o-", color="#2f7d5b")
    ax[1].set_xlabel("ritardi x (1 = fit, 0 = nessuno)"); ax[1].set_title("B  Cambio i ritardi")
    ax[2].plot(t, x.mean(axis=0), color="#c2410c", lw=0.8)
    ax[2].set_xlabel("tempo (s)"); ax[2].set_ylabel("attivita' media"); ax[2].set_title("C  Senza rumore")
    for axis in ax:
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "Come leggerla: A, se il picco c'e' gia' a 0 nasce nel nodo; B, se si sposta coi ritardi la rete conta; "
                         "C, se si spegne e' il rumore a tenerlo acceso. Punti mancanti = rete instabile.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(run / "figure" / "origine_alfa.png", dpi=140)
    plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
