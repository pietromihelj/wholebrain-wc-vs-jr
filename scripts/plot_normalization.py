"""Normalizzazione del connettoma: cosa cambia, per nodo, con tre scelte.

Uso (dalla radice, ambiente `wholebrain`):  python scripts/plot_normalization.py
Scrive results/anatomia/figure/connettoma_normalizzazione.png. Il connettoma ENIGMA e' simmetrico: forza in ingresso = in uscita.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import warnlog  # noqa: E402,F401  (avvisi nel file di log)
from src import versions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
C = np.load(ROOT / "data/external/enigma/sc_ctx.npy")
s = C.sum(1)                       # forza in ingresso di ogni regione
lam = np.linalg.eigvalsh(C).max()  # raggio spettrale (matrice simmetrica)
mean_s = s.mean()
print(f"forza media {mean_s:.1f} | raggio spettrale {lam:.1f} | rapporto {lam / mean_s:.2f} | forza min/max {s.min():.0f}/{s.max():.0f}")

opts = {"A: dividi per la forza media": s / mean_s,
        "B: dividi per il raggio spettrale": s / lam,
        "C: riga per riga (ogni nodo = 1)": np.ones_like(s)}
cols = ["#1f5fa6", "#6fa0d6", "#c2410c"]
order = np.argsort(s)
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(wspace=0.28, width_ratios=[1.3, 1]), facecolor="white")
ax = axs[0]
for (k, v), c in zip(opts.items(), cols):
    ax.plot(range(68), v[order], color=c, lw=2.2, label=k)
ax.set_xlabel("le 68 regioni, ordinate dalla meno alla più connessa", fontsize=9)
ax.set_ylabel("input totale ricevuto per G = 1", fontsize=9)
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_title("A  Quanto input riceve ogni regione", loc="left", fontsize=11)

ax = axs[1]
ax.hist(s, bins=15, color="#6fa0d6", edgecolor="white")
ax.axvline(mean_s, color=INK, lw=1.5); ax.axvline(lam, color="#c2410c", lw=1.5, ls="--")
ax.text(mean_s - 3, ax.get_ylim()[1] * 0.95, f"media {mean_s:.0f}", ha="right", va="top", fontsize=9)
ax.text(lam + 3, ax.get_ylim()[1] * 0.95, f"raggio spettrale {lam:.0f}", ha="left", va="top", fontsize=9, color="#c2410c")
ax.set_xlabel("forza in ingresso grezza (somma dei pesi di una riga)", fontsize=9); ax.set_ylabel("numero di regioni", fontsize=9)
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_title("B  La scala grezza è arbitraria", loc="left", fontsize=11)
versions.keep(ROOT / "results/anatomia")
(ROOT / "results/anatomia/figure").mkdir(parents=True, exist_ok=True)
out = ROOT / "results/anatomia/figure/connettoma_normalizzazione.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("salvato", out)
