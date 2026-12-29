"""Figura del connettoma ENIGMA (DK 68): matrice, rete sui centroidi e peso vs distanza.

Uso (dalla radice, ambiente `wholebrain`):  python scripts/plot_connectome.py
Legge data/external/enigma e data/external/anatomy; scrive results/anatomia/figure/connectome_enigma.png.
Un solo tono (blu chiaro -> scuro) per il peso: e' una grandezza, non una categoria.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import warnlog  # noqa: E402,F401  (avvisi nel file di log)
from src import versions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
CMAP = LinearSegmentedColormap.from_list("peso", ["#dbe7f5", "#6fa0d6", "#1f5fa6", "#08306b"])

sc = np.load(ROOT / "data/external/enigma/sc_ctx.npy")
reg = [l.strip() for l in open(ROOT / "data/external/anatomy/region_names.txt")]
cent = np.load(ROOT / "data/external/anatomy/centroids_mm.npy")
D = np.load(ROOT / "data/external/anatomy/distances_mm.npy")
n = len(reg)
vmin, vmax = sc[sc > 0].min(), sc.max()

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(15, 8.2), facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1.25, 1], wspace=0.30, hspace=0.34)

# --- A: matrice -----------------------------------------------------------------------
ax = fig.add_subplot(gs[:, 0])
M = np.ma.masked_where(sc <= 0, sc)
cmap = CMAP.copy(); cmap.set_bad("#f6f8fa")
im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
ax.axhline(33.5, color=INK, lw=0.8); ax.axvline(33.5, color=INK, lw=0.8)
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels([r[2:] for r in reg], rotation=90, fontsize=5.2)
ax.set_yticklabels([r[2:] for r in reg], fontsize=5.2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.annotate("emisfero sinistro", (0.25, 1.012), xycoords="axes fraction", ha="center", fontsize=9, color=MUTED)
ax.annotate("emisfero destro", (0.75, 1.012), xycoords="axes fraction", ha="center", fontsize=9, color=MUTED)
ax.annotate("sinistro", (-0.31, 0.75), xycoords="axes fraction", va="center", rotation=90, fontsize=9, color=MUTED)
ax.annotate("destro", (-0.31, 0.25), xycoords="axes fraction", va="center", rotation=90, fontsize=9, color=MUTED)
for i in range(34):  # diagonale omotopica: stessa regione L-R
    ax.plot(34 + i, i, marker="s", ms=1.6, mfc="none", mec="#c2410c", mew=0.5)
ax.set_title("A  Matrice dei pesi", loc="left", fontsize=11, pad=22)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("peso ENIGMA (log, valori non nulli)", fontsize=8.5)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=0)

# --- B: rete sui centroidi (vista dall'alto) ---------------------------------------------
ax = fig.add_subplot(gs[0, 1])
strength = sc.sum(1)
iu = np.triu_indices(n, 1)
edges = sorted(zip(sc[iu], iu[0], iu[1]), key=lambda e: e[0])
edges = [e for e in edges if e[0] >= np.quantile(sc[sc > 0], 0.75)]   # 25% archi piu' forti
for w, i, j in edges:
    t = (w - vmin) / (vmax - vmin)
    ax.plot([cent[i, 0], cent[j, 0]], [cent[i, 1], cent[j, 1]], color=CMAP(t), lw=0.45 + 1.3 * t, alpha=0.75, zorder=1)
ax.scatter(cent[:, 0], cent[:, 1], s=14 + 90 * (strength - strength.min()) / np.ptp(strength),
           c="white", edgecolors=INK, linewidths=0.8, zorder=3)
for i in range(n):
    if reg[i].startswith("L_") and reg[i][2:] in ("lateraloccipital", "precentral", "superiorfrontal", "inferiorparietal", "insula", "middletemporal"):
        ax.annotate(reg[i][2:], cent[i, :2], xytext=(6, 4), textcoords="offset points", ha="left", fontsize=6.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=4)
ax.set_aspect("equal"); ax.set_xlabel("x (mm):  sinistra ← → destra", fontsize=8.5); ax.set_ylabel("y (mm):  posteriore ← → anteriore", fontsize=8.5)
ax.tick_params(labelsize=7.5)
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("B  Rete vista dall'alto (25% degli archi più forti)", loc="left", fontsize=11)

# --- C: peso vs distanza -------------------------------------------------------------------
ax = fig.add_subplot(gs[1, 1])
d = D[iu]; w = sc[iu]; m = w > 0
ax.scatter(d[m], w[m], s=10, color="#1f5fa6", alpha=0.5, linewidths=0)
r = np.corrcoef(d[m], w[m])[0, 1]
ax.set_xlabel("distanza tra centroidi (mm)", fontsize=8.5); ax.set_ylabel("peso (log)", fontsize=8.5)
ax.tick_params(labelsize=7.5); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.text(0.98, 0.96, f"{int(m.sum())} archi presenti (correlazione {r:.2f})\n{int((~m).sum())} archi assenti non mostrati", transform=ax.transAxes,
        ha="right", va="top", fontsize=8.5, color=INK)
ax.set_title("C  Peso contro distanza: gli archi forti sono vicini", loc="left", fontsize=11)

fig.text(0.02, 0.005, "Grigio = nessun arco; quadratini arancio = coppie omotopiche (stessa regione nei due emisferi). "
         "Cerchi del pannello B: più grande = nodo con più forza totale. Distanze tra centroidi sulla superficie white di fsaverage.",
         fontsize=8, color=MUTED)
out = ROOT / "results/anatomia/figure"
versions.keep(ROOT / "results/anatomia")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "connectome_enigma.png", dpi=200, bbox_inches="tight", facecolor="white")
print("salvato", out / "connectome_enigma.png")
