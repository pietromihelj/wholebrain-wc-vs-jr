"""Cosa sposta il gradiente h: tau_i = tau_0 * exp(gamma * z_i), con z = h standardizzato sulle 68 regioni.

Uso (dalla radice, ambiente `wholebrain`):  python scripts/plot_gradient_effect.py
Scrive results/anatomia/figure/gradiente_effetto_tau.png. Illustrazione: nel baseline gamma = 0 (tutte le regioni uguali).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import warnlog  # noqa: E402,F401  (avvisi nel file di log)
from src import versions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
SEQ = LinearSegmentedColormap.from_list("seq", ["#dbe7f5", "#6fa0d6", "#1f5fa6", "#08306b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})

cent = np.load(ROOT / "data/external/anatomy/centroids_mm.npy")
h = pd.read_csv(ROOT / "data/external/enigma/gradient_fc1_dk68.csv")["value_brainspace_fc_g1"].to_numpy(float)
z = (h - h.mean()) / h.std()
print("corr(h, y anteriore-posteriore) =", round(np.corrcoef(h, cent[:, 1])[0, 1], 2),
      "| corr(h, z altezza) =", round(np.corrcoef(h, cent[:, 2])[0, 1], 2))

fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.3), facecolor="white")
ax = axs[0]
xs = np.linspace(-2, 2, 100)
for gam, c in ((0.1, "#6fa0d6"), (0.2, "#1f5fa6"), (0.3, "#08306b")):
    ax.plot(xs, np.exp(gam * xs), color=c, lw=2.2, label=f"γ = {gam}")
ax.axhline(1, color=MUTED, lw=0.8, ls=":")
ax.plot(z, np.full_like(z, 0.52), "|", color=INK, ms=9, alpha=0.6)
ax.text(0.02, 0.12, "tacche = le 68 regioni", transform=ax.transAxes, fontsize=8, color=MUTED)
ax.set_xlabel("posizione sul gradiente, h standardizzato (0 = media; + = associativo)", fontsize=9)
ax.set_ylabel("τᵢ / τ₀  (scala temporale della regione)", fontsize=9)
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("A  γ regola quanto τ cambia lungo il gradiente", loc="left", fontsize=11)

ax = axs[1]
gam = 0.2
t = np.exp(gam * z)
sca = ax.scatter(cent[:, 0], cent[:, 1], c=t, cmap=SEQ, s=130, edgecolors=INK, linewidths=0.7)
ax.set_aspect("equal"); ax.set_xlabel("x: sinistra ← → destra", fontsize=9); ax.set_ylabel("y: posteriore ← → anteriore", fontsize=9)
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
cb = fig.colorbar(sca, ax=ax, fraction=0.04, pad=0.03); cb.set_label("τᵢ / τ₀", fontsize=9)
cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=8)
ax.set_title(f"B  Esempio con γ = {gam}: τ più lento = scuro", loc="left", fontsize=11)
fig.text(0.02, -0.02, "Con γ = 0 tutte le regioni hanno τ = τ₀ (baseline). Con γ = 0.2 la regione più lenta ha τ circa 2 volte quella più veloce. "
         "La frequenza propria di una regione scala come 1/τ.", fontsize=8.5, color=MUTED)
versions.keep(ROOT / "results/anatomia")
(ROOT / "results/anatomia/figure").mkdir(parents=True, exist_ok=True)
out = ROOT / "results/anatomia/figure/gradiente_effetto_tau.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("salvato", out)
