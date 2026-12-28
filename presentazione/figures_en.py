"""Versioni inglesi delle figure del progetto, salvate in presentazione/img (results/ non viene toccata).

Le figure di anatomia si ottengono rieseguendo gli script originali e traducendo le scritte al momento del
salvataggio; le tracce del nodo singolo si ridisegnano con la stessa ricetta di scripts/02_single_node.py.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ordine importante: le frasi lunghe prima delle parole che contengono
WORDS = [
    # leadfield
    ("lobo occipitale (visione)", "occipital lobe (vision)"), ("corteccia motoria", "motor cortex"),
    ("corteccia uditiva / temporale", "auditory / temporal cortex"),
    ("corteccia visiva primaria (parete mediale)", "primary visual cortex (medial wall)"),
    ("Topografia di sinistra", "Left region: scalp map"), ("Topografia di destra", "Right region: scalp map"),
    ("Dove sta la regione\n(vista dall'alto, naso in alto)", "Where the region is\n(top view, nose up)"),
    ("Tensione su ogni elettrodo prodotta da UN dipolo medio della regione con attività unitaria.",
     "Voltage on each electrode produced by ONE average dipole of the region with unit activity."),
    ("Colore normalizzato per riga (stessa scala per sinistra e destra); la scala assoluta è libera (guadagno g).",
     "Colour normalised per row (same scale left and right); the absolute scale is free (gain g)."),
    ("negativo", "negative"), ("positivo", "positive"),
    # distanze e ritardi
    ("A  Distanza tra i centroidi", "A  Distance between centroids"), ("distanza (mm)", "distance (mm)"),
    ("ritardo mediano misurato", "measured median delay"), ("ritardo = distanza / v  (ms)", "delay = distance / v  (ms)"),
    ("numero di archi presenti", "number of connections"), ("B  Ritardi sugli archi del connettoma", "A  Delays on the connectome edges"),
    ("regione j (sorgente)", "region j (source)"), ("come arriva a i:", "as received by i:"), ("ritardo", "delay"),
    ("tempo (ms)", "time (ms)"), ("attività", "activity"),
    ("C  Cosa fa il delay (oscillazione a", "B  What the delay does (oscillation at"), ("arco di", "distance"),
    # connettoma
    ("emisfero sinistro", "left hemisphere"), ("emisfero destro", "right hemisphere"),
    ("A  Matrice dei pesi", "A  Weight matrix"), ("peso ENIGMA (log, valori non nulli)", "ENIGMA weight (log, non-zero values)"),
    ("x (mm):  sinistra ← → destra", "x (mm):  left ← → right"), ("y (mm):  posteriore ← → anteriore", "y (mm):  back ← → front"),
    ("B  Rete vista dall'alto (25% degli archi più forti)", "B  Network from above (strongest 25% of edges)"),
    ("distanza tra centroidi (mm)", "distance between centroids (mm)"), ("peso (log)", "weight (log)"),
    ("archi presenti (correlazione", "edges present (correlation"), ("archi assenti non mostrati", "absent edges not shown"),
    ("C  Peso contro distanza: gli archi forti sono vicini", "C  Weight vs distance: strong edges are short"),
    ("Grigio = nessun arco; quadratini arancio = coppie omotopiche (stessa regione nei due emisferi). ",
     "Grey = no edge; orange squares = homotopic pairs (same region in the two hemispheres). "),
    ("Cerchi del pannello B: più grande = nodo con più forza totale. Distanze tra centroidi sulla superficie white di fsaverage.",
     "Panel B circles: larger = node with more total strength. Centroid distances on the fsaverage white surface."),
    ("sinistro", "left"), ("destro", "right"),
]


def tr(s: str) -> str:
    if s in ("S", "D"):                       # sinistra / destra sui punti del leadfield
        return {"S": "L", "D": "R"}[s]
    for it, en in WORDS:
        s = s.replace(it, en)
    return s


def anatomy(out: Path) -> None:
    """Riesegue i due script di anatomia: ogni figura va in out/<nome>_en.png, tradotta."""
    original = Figure.savefig

    def save(fig, fname, *args, **kw):
        fig.canvas.draw()
        for ax in fig.axes:                                   # le etichette fisse degli assi vanno cambiate alla fonte
            for axis in (ax.xaxis, ax.yaxis):
                fmt = axis.get_major_formatter()
                if isinstance(fmt, FixedFormatter):
                    fmt.seq = [tr(s) for s in fmt.seq]
        for t in fig.findobj(Text):
            t.set_text(tr(t.get_text()))
        return original(fig, out / f"{Path(fname).stem}_en.png", *args, **kw)

    Figure.savefig = save
    try:
        for script in ("plot_connectome.py", "plot_anatomy_checks.py"):
            runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")
    finally:
        Figure.savefig = original
        plt.close("all")
        plt.rcdefaults()


def traces(out: Path) -> Path:
    """Tracce dei due nodi nei tre regimi (stessi casi e stessa scala di scripts/02_single_node.py)."""
    from src.nodes import JansenRit, WilsonCowan, with_params

    cfg = {"WC": (WilsonCowan(), "P", "E", np.array([0.02, 0.0])),
           "JR": (JansenRit(), "p", "y1 − y2 (mV)", np.array([0, 0.5, 0, 0, 0, 0.0]))}
    scans = {k: pd.read_csv(ROOT / f"results/nodo_singolo/grezzi/nodo_scan_{k}.csv") for k in cfg}
    cases = [("WC", 2.0, "stable point + noise"), ("WC", 4.8, "near Hopf + noise"), ("WC", 6.5, "limit cycle"),
             ("JR", 500.0, "stable point + noise"), ("JR", 330.0, "near Hopf + noise"), ("JR", 220.0, "limit cycle")]
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.4), facecolor="white", gridspec_kw=dict(hspace=0.55, wspace=0.22))
    for (k, v, desc), ax in zip(cases, axs.ravel()):
        model, drive, label, perturb = cfg[k]
        m = with_params(model, **{drive: v})
        fp = max(m.fixed_points(), key=lambda y: m.readout @ y)
        md = m.modes(fp)
        sc = scans[k][(scans[k].drive - v).abs() < 1e-6]
        f_ref = float(sc[sc.lc].lc_freq_hz.iloc[0]) if (not md.stable and sc.lc.any()) else md.freq_hz
        kk = 10.0 / f_ref if k == "WC" else 1.0
        m = with_params(m, time_scale=kk, sigma=0.0)
        target = 0.004 if k == "WC" else 0.15
        grid = np.linspace(0.05, 200, 4000)
        sigma = target / np.sqrt(np.trapezoid(with_params(m, sigma=1.0).linear_psd(grid, fp), grid)) if md.stable else 0.1 * target
        m = with_params(m, sigma=sigma)
        t, y = m.simulate(fp + (0 * perturb if md.stable else perturb), T=6.0, dt=2e-4, noise=True, decim=5, burn=3.0)
        ax.plot(t - t[0], m.readout @ y[0], color="#1f2933", lw=0.9)
        ax.set_title(f"{k}  {desc}\ndrive {v:g}, k = {kk:.2f}, f = {f_ref * kk:.1f} Hz", loc="left", fontsize=12)
        ax.set_xlabel("time (s)", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    path = out / "nodo_tracce_en.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
