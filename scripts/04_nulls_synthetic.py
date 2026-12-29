"""Milestone 5 su DATI SINTETICI: il protocollo dei null, per verificare che il CODICE distingue il vero dai null.

Uso:   python scripts/04_nulls_synthetic.py --model wc --n 10
Dati: generati dal modello lineare col connettoma e i ritardi "veri" (nessuna simulazione stocastica: il bersaglio e'
esatto, quindi un null che pareggia sarebbe un fallimento del protocollo, non rumore). Poi si rifitta con lo stesso
budget: connettoma vero, rimescolato (grado conservato), geometrico exp(-d/lambda), G=0, ritardi rimescolati,
ritardi uniformi, nessun ritardo. Atteso: il modello vero ha loss ~0 e i null peggio, di quanto dipende dalla
sensibilita' dello spettro a quell'ingrediente (puo' essere poca: e' un risultato, non un errore).
Scrive results/sintetico/report/nulls_sintetici_<modello>.md.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import nulls  # noqa: E402
from src.progress import P  # noqa: E402
from src.fitting import FitSpec, fit_group, synthetic_target  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402
from src import versions  # noqa: E402

TRUTH = {"wc": dict(G=0.15, drive=1.8, time_scale=0.3), "jr": dict(G=10.0, drive=400.0, time_scale=0.9)}
FREQS = np.arange(2.0, 30.1, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wc")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--seed", type=int, default=69)
    ap.add_argument("--maxiter", type=int, default=25)
    a = ap.parse_args()
    versions.keep(ROOT / "results/sintetico")
    an = synthetic_anatomy(n=a.n, n_channels=a.channels, seed=a.seed)
    truth = TRUTH[a.model]
    true_spec = FitSpec(model=a.model, anatomy=an, freqs=FREQS)
    tgt = synthetic_target(true_spec, truth, gain=1.0, floor=0.0)
    try:
        lam = nulls.estimate_lambda(an.C, an.D)
    except ValueError:                                   # connettoma sintetico piccolo: pesi senza trend di distanza
        lam = float(np.median(an.D[an.C > 0]))
    variants = {
        "vero": dict(),
        "connettoma rimescolato": dict(connectome=nulls.shuffled_connectome(an.C, an.D, seed=a.seed)),
        "connettoma geometrico": dict(connectome=nulls.geometric_connectome(an.D, lam, density=(an.C > 0).sum() / an.C.size)),
        "G = 0": dict(bounds={"G": (0.0, 1e-9)}),
        "ritardi rimescolati": dict(delays_D=nulls.shuffled_delays(an.D, a.seed)),
        "ritardi uniformi": dict(delays_D=nulls.uniform_delays(an.D)),
        "nessun ritardo": dict(delay_scale=0.0),
    }
    x0 = np.array([truth["G"], truth["drive"], truth["time_scale"]]) * 1.1
    rows = []
    P.open(f"null sintetici {a.model}", len(variants), two_lines=False)
    for name, kw in variants.items():
        t0 = time.time()
        sp = FitSpec(model=a.model, anatomy=an, freqs=FREQS, **kw)
        with P.fit(name):
            r = fit_group(sp, tgt, seed=a.seed, maxiter=a.maxiter, popsize=8, x0=x0)
        rows.append((name, r.loss, r.theta["G"], r.theta["drive"], r.theta["time_scale"], time.time() - t0, r.stuck_at_penalty))
    P.close()
    out = [f"# Null sintetici, modello {a.model.upper()}, n={a.n}, seed={a.seed}", "",
           "Dati sintetici esatti dal modello vero; ogni riga rifittata con lo stesso budget.", "",
           "| ingrediente | loss | G | drive | time_scale | tempo (s) |", "| --- | --- | --- | --- | --- | --- |"]
    for n_, l, g, d, k, t, st in rows:
        out.append(f"| {n_}{' (nessuna soluzione stabile)' if st else ''} | {l:.3e} | {g:.4g} | {d:.4g} | {k:.4g} | {t:.0f} |")
    (ROOT / "results/sintetico/report").mkdir(parents=True, exist_ok=True)
    (ROOT / f"results/sintetico/report/nulls_sintetici_{a.model}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
