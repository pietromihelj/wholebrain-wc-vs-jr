"""Figure dei controlli sull'anatomia: topografie del leadfield, distanze/ritardi, gradiente h.

Uso (dalla radice, ambiente `wholebrain`):  python scripts/plot_anatomy_checks.py
Legge data/external/{anatomy,enigma}; scrive results/anatomia/figure/{leadfield_topografie,distanze_ritardi,gradiente_h}.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import warnlog  # noqa: E402,F401  (avvisi nel file di log)
from src import versions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "data/external/anatomy"
OUT = ROOT / "results/anatomia/figure"
versions.keep(ROOT / "results/anatomia")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
SEQ = LinearSegmentedColormap.from_list("seq", ["#dbe7f5", "#6fa0d6", "#1f5fa6", "#08306b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})

L = np.load(A / "leadfield_dk68.npy")
cent = np.load(A / "centroids_mm.npy")
D = np.load(A / "distances_mm.npy")
sc = np.load(ROOT / "data/external/enigma/sc_ctx.npy")
reg = [l.strip() for l in open(A / "region_names.txt")]
ch = [l.strip() for l in open(A / "channel_names.txt")]
n = len(reg)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ============ 1) topografie del leadfield ====================================================
info = mne.create_info(ch, 250.0, "eeg")
info.set_montage(mne.channels.make_standard_montage("fsaverage_1005"), verbose=False)
rows = [("lateraloccipital", "lobo occipitale (visione)"), ("precentral", "corteccia motoria"),
        ("superiortemporal", "corteccia uditiva / temporale"), ("pericalcarine", "corteccia visiva primaria (parete mediale)")]
fig, axs = plt.subplots(len(rows), 3, figsize=(8.6, 11), gridspec_kw=dict(width_ratios=[1, 1, 1], wspace=0.08, hspace=0.18),
                        facecolor="white")
for r, (name, desc) in enumerate(rows):
    iL, iR = reg.index("L_" + name), reg.index("R_" + name)
    ax = axs[r, 0]
    ax.scatter(cent[:, 0], cent[:, 1], s=14, color="#d5dbe1", zorder=1)
    for i, t in ((iL, "S"), (iR, "D")):
        ax.scatter(*cent[i, :2], s=95, color=INK, zorder=3)
        ax.annotate(t, cent[i, :2], xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel(f"{name}\n{desc}", fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
    m = np.abs(L[:, [iL, iR]]).max()
    for c, (i, t) in enumerate(((iL, "sinistra"), (iR, "destra")), start=1):
        im, _ = mne.viz.plot_topomap(L[:, i], info, axes=axs[r, c], show=False, cmap="RdBu_r", vlim=(-m, m),
                                     contours=0, sensors=True, res=96, extrapolate="head")
        if r == 0:
            axs[r, c].set_title(f"Topografia di {t}", fontsize=10)
    if r == 0:
        ax.set_title("Dove sta la regione\n(vista dall'alto, naso in alto)", fontsize=10)
cax = fig.add_axes([0.42, 0.085, 0.35, 0.010])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-m, 0, m])
cb.ax.set_xticklabels(["negativo", "0", "positivo"], fontsize=8)
cb.outline.set_visible(False); cb.ax.tick_params(length=0)
fig.text(0.5, 0.025, "Tensione su ogni elettrodo prodotta da UN dipolo medio della regione con attività unitaria.\n"
         "Colore normalizzato per riga (stessa scala per sinistra e destra); la scala assoluta è libera (guadagno g).",
         ha="center", fontsize=8.5, color=MUTED)
fig.savefig(OUT / "leadfield_topografie.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ============ 2) distanze e ritardi ========================================================
iu = np.triu_indices(n, 1)
present = sc[iu] > 0
d_pres = D[iu][present]
fig = plt.figure(figsize=(15, 4.9), facecolor="white")
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1.15], wspace=0.32)

ax = fig.add_subplot(gs[0])
im = ax.imshow(D, cmap=SEQ, interpolation="nearest")
ax.axhline(33.5, color=INK, lw=0.8); ax.axvline(33.5, color=INK, lw=0.8)
ax.set_xticks([17, 51]); ax.set_xticklabels(["sinistro", "destro"], fontsize=9)
ax.set_yticks([17, 51]); ax.set_yticklabels(["sinistro", "destro"], fontsize=9, rotation=90, va="center")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02); cb.set_label("distanza (mm)", fontsize=8.5)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=0)
ax.set_title("A  Distanza tra i centroidi", loc="left", fontsize=11)

ax = fig.add_subplot(gs[1])
tones = {3.9: "#6fa0d6", 5.0: "#1f5fa6", 10.0: "#08306b"}
bins = np.arange(0, 41, 1.0)
for v, c in tones.items():
    ax.hist(d_pres / v, bins=bins, histtype="step", lw=1.8, color=c, label=f"v = {v:g} m/s")
ax.axvspan(10.2 - 0.5, 10.2 + 0.5, color="#c2410c", alpha=0.25, lw=0)
ax.annotate("ritardo mediano misurato\n(Lemaréchal 2022, ~10 ms)", (10.2, ax.get_ylim()[1] * 0.97), xytext=(15, 0), textcoords="offset points",
            fontsize=8, va="top", color="#c2410c")
ax.set_xlabel("ritardo = distanza / v  (ms)", fontsize=9); ax.set_ylabel("numero di archi presenti", fontsize=9)
ax.legend(frameon=False, fontsize=8.5, loc="center right"); clean(ax)
ax.set_title("B  Ritardi sugli archi del connettoma", loc="left", fontsize=11)

ax = fig.add_subplot(gs[2])
t = np.arange(0, 120, 0.5)
f = 10.0
d_ex = float(np.median(d_pres))
ax.plot(t, np.sin(2 * np.pi * f * t / 1000), color=INK, lw=2, label="regione j (sorgente)")
for v, c in ((5.0, "#1f5fa6"), (2.0, "#6fa0d6")):
    tau = d_ex / v
    ax.plot(t, np.sin(2 * np.pi * f * (t - tau) / 1000), color=c, lw=2, ls="-" if v == 5 else "--",
            label=f"come arriva a i: v={v:g} m/s, ritardo {tau:.0f} ms = {360 * f * tau / 1000:.0f}°")
ax.set_xlabel("tempo (ms)", fontsize=9); ax.set_yticks([]); ax.set_ylabel("attività", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17)); clean(ax)
ax.set_title(f"C  Cosa fa il ritardo (oscillazione a {f:g} Hz, arco di {d_ex:.0f} mm)", loc="left", fontsize=11)
fig.savefig(OUT / "distanze_ritardi.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ============ 3) gradiente h ============================================================
g = pd.read_csv(ROOT / "data/external/enigma/gradient_fc1_dk68.csv")
h = g["value_brainspace_fc_g1"].to_numpy(float)
assert list(g["label"]) == reg, "ordine regioni del gradiente diverso da quello dell'anatomia"
names = [r[2:] for r in reg[:34]]
hm = (h[:34] + h[34:]) / 2
order = np.argsort(hm)
fig = plt.figure(figsize=(15, 7.6), facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], wspace=0.22, hspace=0.30, right=0.90)
ax = fig.add_subplot(gs[:, 0])
colors = [SEQ((hm[i] - h.min()) / np.ptp(h)) for i in order]
ax.barh(range(34), hm[order], color=colors, height=0.78)
ax.set_yticks(range(34)); ax.set_yticklabels([names[i] for i in order], fontsize=7.5)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlabel("h  (media sinistra/destra; unità arbitrarie)", fontsize=9)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("A  Gradiente h: dalle aree sensorimotorie (basso) a quelle associative (alto)", loc="left", fontsize=11)
for k, (title, xi, yi, xl, yl) in enumerate((("B  Vista dall'alto", 0, 1, "x: sinistra ← → destra", "y: posteriore ← → anteriore"),
                                                ("C  Vista laterale", 1, 2, "y: posteriore ← → anteriore", "z: basso ← → alto"))):
    ax = fig.add_subplot(gs[k, 1])
    sca = ax.scatter(cent[:, xi], cent[:, yi], c=h, cmap=SEQ, vmin=h.min(), vmax=h.max(), s=120, edgecolors=INK, linewidths=0.7)
    ax.set_aspect("equal"); ax.set_xlabel(xl, fontsize=8.5); ax.set_ylabel(yl, fontsize=8.5); ax.tick_params(labelsize=7.5)
    clean(ax); ax.set_title(title, loc="left", fontsize=11)
cb = fig.colorbar(sca, cax=fig.add_axes([0.93, 0.25, 0.012, 0.5])); cb.set_label("h", fontsize=9)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=0)
fig.text(0.02, 0.005, "Gradiente funzionale principale di BrainSpace (dati HCP), mediato nelle 68 regioni. Pannello C: sinistro e destro sovrapposti nella vista laterale.",
         fontsize=8, color=MUTED)
fig.savefig(OUT / "gradiente_h.png", dpi=170, bbox_inches="tight", facecolor="white")
print("salvate:", sorted(p.name for p in OUT.glob("*.png")))
