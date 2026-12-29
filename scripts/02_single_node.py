"""Milestone 1 - nodo singolo: Wilson-Cowan (WC) vs Jansen-Rit (JR).

Uso (dalla radice, ambiente `wholebrain`):  python scripts/02_single_node.py
Scrive:
  results/nodo_singolo/figure/nodo_{biforcazioni,mappa_scala_temporale,tracce,spettri_lineare_vs_simulato}.png
  results/nodo_singolo/{grezzi/nodo_scan_{WC,JR}.csv, tabelle/nodo_*.csv, report/nodo_singolo.md}

Che cosa fa (in ordine):
 1. Scansione del drive (WC: P, JR: p): punti fisso, stabilita', frequenza e smorzamento relativo del modo
    dominante, ampiezza/frequenza del ciclo limite (simulazione deterministica).
 2. Regimi per intervallo di drive e punti di Hopf.
 3. Mappa frequenza = scala_temporale x frequenza(k=1): quale k serve per alfa (8-13 Hz) o gamma (30-80 Hz).
 4. Tracce temporali di esempio nei tre regimi.
 5. Spettro lineare (formula analitica) contro spettro simulato (non lineare, rumoroso) a tre smorzamenti.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.progress import P  # noqa: E402
from src.nodes import JansenRit, WilsonCowan, with_params  # noqa: E402
from src import versions  # noqa: E402

OUT = ROOT / "results/nodo_singolo"
FIG, TAB, RAW, REP = OUT / "figure", OUT / "tabelle", OUT / "grezzi", OUT / "report"
versions.keep(OUT)
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
BLUE, ORANGE, LIGHT = "#1f5fa6", "#c2410c", "#6fa0d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})

CFG = {
    "WC": dict(model=WilsonCowan(), drive="P", grid=np.round(np.arange(0.0, 8.01, 0.1), 3), xlabel="drive P (adimensionale)",
               ro="E (adim.)", lc_thr=2e-3, perturb=np.array([0.02, 0.0]), name="Wilson–Cowan"),
    "JR": dict(model=JansenRit(), drive="p", grid=np.arange(0.0, 701.0, 10.0), xlabel="drive p (impulsi/s)",
               ro="y1 − y2 (mV)", lc_thr=0.05, perturb=np.array([0, 0.5, 0, 0, 0, 0.0]), name="Jansen–Rit"),
}


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fft_peak(x, fs, lo=1.0):
    x = x - x.mean()
    n = 8 * len(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    m = f >= lo
    return float(f[m][np.argmax(p[m])])


# ================================================================================================
# 1) scansione del drive
# ================================================================================================
def scan(key, T=12.0, dt=2e-4, decim=10, burn=9.0):
    c = CFG[key]
    base, name = c["model"], c["drive"]
    rows, ys = [], []
    for v in c["grid"]:
        m = with_params(base, **{name: float(v)})
        fps = m.fixed_points()
        for j, fp in enumerate(fps):
            md = m.modes(fp)
            rows.append(dict(drive=float(v), fp=j, n_fp=len(fps), readout_fp=float(m.readout @ fp), stabile=md.stable,
                             freq_hz_k1=md.freq_hz, smorzamento=md.damping, max_reale_per_s=md.max_real,
                             lc_ptp=np.nan, lc_min=np.nan, lc_max=np.nan, lc_freq_hz=np.nan))
            ys.append(fp)
    df = pd.DataFrame(rows)
    # ciclo limite: simulazione deterministica a partire da vicino a ogni fuoco instabile
    idx = np.where((~df.stabile) & (df.freq_hz_k1 > 0))[0]
    if len(idx):
        mb = with_params(base, **{name: df.drive.to_numpy()[idx]})
        y0 = np.array([ys[i] + c["perturb"] for i in idx])
        _, out = mb.simulate(y0, T=T, dt=dt, noise=False, decim=decim, burn=burn)
        ro = np.einsum("s,rst->rt", base.readout, out)
        fs = 1.0 / (dt * decim)
        for r, i in enumerate(idx):
            df.loc[i, ["lc_ptp", "lc_min", "lc_max"]] = [np.ptp(ro[r]), ro[r].min(), ro[r].max()]
            if np.ptp(ro[r]) > c["lc_thr"]:
                df.loc[i, "lc_freq_hz"] = fft_peak(ro[r], fs)
    df["lc"] = df.lc_ptp > c["lc_thr"]
    return df


def label_regimes(df):
    """Un'etichetta per ogni valore di drive."""
    lab = []
    for v, g in df.groupby("drive"):
        st = g[g.stabile]
        foc = (st.freq_hz_k1 > 0).any()
        lc = g.lc.any()
        if len(st) >= 2:
            s = "bistabile: due attrattori stabili" + (" + ciclo limite" if lc else "")
        elif lc and len(st) == 1:
            s = "bistabile: punto fisso stabile + ciclo limite"
        elif lc:
            s = "ciclo limite"
        elif len(st) == 1 and foc:
            s = "fuoco stabile (risonanza rumorosa)"
        else:
            s = "nodo stabile (nessuna oscillazione)"
        lab.append((v, s))
    return pd.DataFrame(lab, columns=["drive", "regime"])


def regime_intervals(lab):
    out, start, cur, prev = [], None, None, None
    for v, r in zip(lab.drive, lab.regime):
        if r != cur:
            if cur is not None:
                out.append((start, prev, cur))
            start, cur = v, r
        prev = v
    out.append((start, prev, cur))
    return out


def branch_h(df):
    """Per ogni drive, la riga del punto fisso a maggiore attivita' (ramo 'alto')."""
    return df.loc[df.groupby("drive").readout_fp.idxmax()].reset_index(drop=True)


def hopf_points(key, df):
    """Valori di drive dove la parte reale del modo oscillante dominante del ramo alto cambia segno."""
    c = CFG[key]
    h = branch_h(df)
    out = []

    def g(v):
        m = with_params(c["model"], **{c["drive"]: float(v)})
        fp = max(m.fixed_points(), key=lambda y: m.readout @ y)
        lam = np.linalg.eigvals(m.jacobian(fp))
        osc = lam[lam.imag > 1e-9]
        return float(osc[np.argmax(osc.real)].real) if osc.size else np.nan

    for i in range(len(h) - 1):
        a, b = h.iloc[i], h.iloc[i + 1]
        if a.freq_hz_k1 > 0 and b.freq_hz_k1 > 0 and (a.max_reale_per_s < 0) != (b.max_reale_per_s < 0):
            ga, gb = g(a.drive), g(b.drive)
            if np.isfinite(ga) and np.isfinite(gb) and ga * gb < 0:
                v = brentq(g, a.drive, b.drive, xtol=1e-6)
                m = with_params(c["model"], **{c["drive"]: v})
                md = m.modes(max(m.fixed_points(), key=lambda y: m.readout @ y))
                out.append(dict(modello=key, drive=round(v, 3), freq_hz_k1=round(md.freq_hz, 2),
                                verso="stabile -> instabile (aumentando il drive)" if a.max_reale_per_s < 0 else "instabile -> stabile"))
    return out


# ================================================================================================
# main
# ================================================================================================
def main():
    t00 = time.time()
    scans, labs, hopf = {}, {}, []
    P.open("nodo singolo", 2 + 3 + 6, two_lines=False)         # 2 scansioni, 3 figure, 6 confronti di spettro
    for k in CFG:
        with P.fit(f"scansione {k}"):
            scans[k] = scan(k)
        scans[k].round(5).to_csv(RAW / f"nodo_scan_{k}.csv", index=False)
        labs[k] = label_regimes(scans[k])
        hopf += hopf_points(k, scans[k])
    reg_rows = []
    for k in CFG:
        for a, b, r in regime_intervals(labs[k]):
            reg_rows.append(dict(modello=k, drive_da=a, drive_a=b, regime=r))
    df_reg = pd.DataFrame(reg_rows)
    df_hopf = pd.DataFrame(hopf)
    df_reg.to_csv(TAB / "nodo_regimi.csv", index=False)
    df_hopf.to_csv(TAB / "nodo_hopf.csv", index=False)

    # ---- figura 1: biforcazioni ---------------------------------------------------------------------
    with P.fit("figura biforcazioni"):
        fig, axs = plt.subplots(3, 2, figsize=(13, 10), facecolor="white", sharex="col",
                                gridspec_kw=dict(hspace=0.12, wspace=0.22))
        for col, k in enumerate(CFG):
            c, df = CFG[k], scans[k]
            a0, a1, a2 = axs[:, col]
            for stab, color, mk, fc, lab in ((True, BLUE, "o", BLUE, "punto fisso stabile"), (False, ORANGE, "o", "none", "punto fisso instabile")):
                g = df[df.stabile == stab]
                a0.scatter(g.drive, g.readout_fp, s=16, marker=mk, facecolors=fc, edgecolors=color, linewidths=1, label=lab)
            lc = df[df.lc]
            a0.scatter(lc.drive, lc.lc_max, s=9, color=INK, marker="_", label="ciclo limite (max / min)")
            a0.scatter(lc.drive, lc.lc_min, s=9, color=INK, marker="_")
            a0.set_ylabel(c["ro"], fontsize=9); clean(a0)
            a0.set_title(f"{'AB'[col]}  {c['name']}", loc="left", fontsize=12)
            if col == 0:
                a0.legend(frameon=False, fontsize=8, loc="upper left")
            for stab, color, fc in ((True, BLUE, BLUE), (False, ORANGE, "none")):
                g = df[(df.stabile == stab) & (df.freq_hz_k1 > 0)]
                a1.scatter(g.drive, g.freq_hz_k1, s=16, facecolors=fc, edgecolors=color, linewidths=1)
            a1.scatter(lc.drive, lc.lc_freq_hz, s=22, marker="D", color=INK, label="frequenza del ciclo limite (simulata)")
            a1.set_ylabel("frequenza (Hz) a scala temporale 1", fontsize=9); clean(a1)
            if col == 0:
                a1.legend(frameon=False, fontsize=8, loc="upper left")
            g = df[df.freq_hz_k1 > 0]
            for stab, color, fc in ((True, BLUE, BLUE), (False, ORANGE, "none")):
                gg = g[g.stabile == stab]
                a2.scatter(gg.drive, np.clip(gg.smorzamento, -0.5, 2.5), s=16, facecolors=fc, edgecolors=color, linewidths=1)
            a2.axhline(0, color=INK, lw=1)
            for h in df_hopf[df_hopf.modello == k].drive:
                for a in (a0, a1, a2):
                    a.axvline(h, color=MUTED, ls=":", lw=1.2)
                a2.annotate(" Hopf", (h, 0.97), xycoords=("data", "axes fraction"), fontsize=8, color=MUTED, va="top")
            a2.set_ylabel("smorzamento relativo −Re(λ)/|Im(λ)|", fontsize=9); a2.set_xlabel(c["xlabel"], fontsize=9); clean(a2)
        fig.savefig(FIG / "nodo_biforcazioni.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # ---- tabella e figura 2: scala temporale ---------------------------------------------------------
    with P.fit("scala temporale"):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="white", gridspec_kw=dict(wspace=0.32))
        ks = np.geomspace(0.05, 4.0, 200)
        scale_rows = []
        for col, k in enumerate(CFG):
            c, df = CFG[k], scans[k]
            h = branch_h(df)
            f1 = np.where(h.stabile & (h.freq_hz_k1 > 0), h.freq_hz_k1, np.where(h.lc, h.lc_freq_hz, np.nan))   # lineare (fuoco stabile) o del ciclo limite
            F = np.ma.masked_invalid(ks[:, None] * f1[None, :])
            ax = axs[col]
            pcm = ax.pcolormesh(h.drive, ks, F, cmap="Blues", norm=matplotlib.colors.LogNorm(1, 100), shading="auto")
            ax.contour(h.drive, ks, F, levels=[8, 13], colors=[INK], linewidths=1.6)
            ax.contour(h.drive, ks, F, levels=[30, 80], colors=[ORANGE], linewidths=1.6, linestyles="--")
            ax.set_yscale("log"); ax.set_xlabel(c["xlabel"], fontsize=9); ax.set_ylabel("scala temporale k  (τ_eff = τ / k)" if col == 0 else "", fontsize=9)
            ax.text(0.02, 0.04, "linee nere: banda alfa 8 e 13 Hz\ntratteggiate arancio: 30 e 80 Hz (gamma)", transform=ax.transAxes, fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
            cb = fig.colorbar(pcm, ax=ax, fraction=0.04, pad=0.02); cb.set_label("frequenza (Hz): lineare se stabile, simulata se ciclo limite", fontsize=8)
            cb.outline.set_visible(False)
            ax.set_title(f"{'AB'[col]}  {c['name']}: frequenza = k × f(k=1)", loc="left", fontsize=11)
            ref = [0.5, 1.5, 2, 3, 4, 4.9, 6] if k == "WC" else [100, 150, 220, 330, 400, 500, 700]
            for v in ref:
                r = h.iloc[(h.drive - v).abs().argmin()]
                if r.freq_hz_k1 > 0:
                    scale_rows.append(dict(modello=k, drive=r.drive, stabile=bool(r.stabile), freq_hz_k1=round(r.freq_hz_k1, 2),
                                           smorzamento=round(r.smorzamento, 3), k_per_10Hz=round(10 / r.freq_hz_k1, 3),
                                           k_8_13Hz=f"{8 / r.freq_hz_k1:.2f}-{13 / r.freq_hz_k1:.2f}",
                                           k_30_80Hz=f"{30 / r.freq_hz_k1:.2f}-{80 / r.freq_hz_k1:.2f}"))
        fig.savefig(FIG / "nodo_mappa_scala_temporale.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        df_scale = pd.DataFrame(scale_rows)
        df_scale["tau_E_eff_ms_per_10Hz"] = np.round(10.0 / df_scale.k_per_10Hz, 1)   # tau_E = 10 ms / k
        df_scale.to_csv(TAB / "nodo_scala_temporale.csv", index=False)

    # ---- figura 3: tracce nei tre regimi ---------------------------------------------------------------
    with P.fit("tracce"):
        cases = [("WC", 2.0, "fuoco stabile + rumore"), ("WC", 4.8, "vicino a Hopf + rumore"), ("WC", 6.5, "ciclo limite"),
                 ("JR", 500.0, "fuoco stabile + rumore"), ("JR", 330.0, "vicino a Hopf + rumore"), ("JR", 220.0, "ciclo limite")]
        fig, axs = plt.subplots(2, 3, figsize=(14, 6), facecolor="white", gridspec_kw=dict(hspace=0.45, wspace=0.18))
        for (k, v, desc), ax in zip(cases, axs.ravel()):
            c = CFG[k]
            m = with_params(c["model"], **{c["drive"]: v})
            fp = max(m.fixed_points(), key=lambda y: m.readout @ y)
            md = m.modes(fp)
            sc = scans[k][(scans[k].drive - v).abs() < 1e-6]
            f_ref = float(sc[sc.lc].lc_freq_hz.iloc[0]) if (not md.stable and sc.lc.any()) else md.freq_hz   # ciclo limite: frequenza simulata
            kk = 10.0 / f_ref if k == "WC" else 1.0           # WC: scala temporale per avere ~10 Hz
            m = with_params(m, time_scale=kk, sigma=0.0)
            sig_target = 0.004 if k == "WC" else 0.15
            sd1 = np.sqrt(np.trapezoid(with_params(m, sigma=1.0).linear_psd(np.linspace(0.05, 200, 4000), fp), np.linspace(0.05, 200, 4000))) if md.stable else 1.0
            sigma = sig_target / sd1 if md.stable else (0.1 * sig_target)
            m = with_params(m, sigma=sigma)
            t, y = m.simulate(fp + (0 * c["perturb"] if md.stable else c["perturb"]), T=6.0, dt=2e-4, noise=True, decim=5, burn=3.0)
            ro = m.readout @ y[0]
            ax.plot(t - t[0], ro, color=INK, lw=0.8)
            ax.set_title(f"{k}  {desc}\n"
                         f"drive {v:g}, k = {kk:.2f}, f = {f_ref * kk:.1f} Hz, smorzamento = {min(md.damping, 9.99):.3f}", loc="left", fontsize=9)
            ax.set_xlabel("tempo (s)", fontsize=9); ax.set_ylabel(c["ro"], fontsize=9); clean(ax)
        fig.savefig(FIG / "nodo_tracce.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # ---- figura 4 e tabella: spettro lineare vs simulato -------------------------------------------------
    rows = []
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), facecolor="white", gridspec_kw=dict(hspace=0.4, wspace=0.25))
    targets = {"WC": [0.01, 0.08, 0.38], "JR": [0.01, 0.08, 0.3]}
    for r, k in enumerate(CFG):
        c, df = CFG[k], scans[k]
        h = branch_h(df)
        mono = set(labs[k].loc[labs[k].regime == "fuoco stabile (risonanza rumorosa)", "drive"])   # solo drive con UN attrattore
        pool = h[h.drive.isin(mono) & h.stabile & (h.freq_hz_k1 > 0) & np.isfinite(h.smorzamento)]
        for col, tg in enumerate(targets[k]):
            with P.fit(f"spettro {k} {col + 1} di 3"):
                row = pool.iloc[(pool.smorzamento - tg).abs().argmin()]
                m = with_params(c["model"], **{c["drive"]: float(row.drive)})
                fp = max(m.fixed_points(), key=lambda y: m.readout @ y)
                md = m.modes(fp)
                kk = 10.0 / md.freq_hz if k == "WC" else 1.0
                m = with_params(m, time_scale=kk, sigma=1.0)
                fgrid = np.linspace(0.05, 300, 6000)
                sd1 = np.sqrt(np.trapezoid(m.linear_psd(fgrid, fp), fgrid))
                m = with_params(m, sigma=(0.001 if k == "WC" else 0.03) / sd1)
                fs = 1000.0
                t0 = time.time()
                _, y = m.simulate(fp, T=62.0, dt=5e-4, n_runs=8, noise=True, decim=2, burn=2.0)
                ro = np.einsum("s,rst->rt", m.readout, y)
                f, Pw = welch(ro, fs=fs, nperseg=4000, detrend="constant", axis=-1)
                Ps = Pw.mean(0)
                Pl = m.linear_psd(f, fp)
                sel = (f >= 2) & (f <= 30)
                fl, fsm = f[sel][np.argmax(Pl[sel])], f[sel][np.argmax(Ps[sel])]
                corr = float(np.corrcoef(np.log10(Pl[sel]), np.log10(Ps[sel]))[0, 1])
                err = float(np.mean(np.abs(np.log10(Pl[sel] / Ps[sel]))))
                rows.append(dict(modello=k, drive=float(row.drive), k=round(kk, 3), smorzamento=round(md.damping, 3),
                                 picco_lineare_hz=round(float(fl), 2), picco_simulato_hz=round(float(fsm), 2),
                                 correlazione_logPSD_2_30Hz=round(corr, 4), errore_medio_log10=round(err, 3),
                                 std_osservata=float(ro.std()), tempo_s=round(time.time() - t0, 1)))
                ax = axs[r, col]
                ax.semilogy(f[f <= 40], Ps[f <= 40], color=LIGHT, lw=2.4, label="simulato (non lineare, 8 corse)")
                ax.semilogy(f[f <= 40], Pl[f <= 40], color=INK, lw=1.4, ls="--", label="formula lineare")
                ax.set_xlabel("frequenza (Hz)", fontsize=9); ax.set_ylabel(f"PSD di {c['ro']}", fontsize=9); clean(ax)
                ax.set_title(f"{k}  smorzamento {md.damping:.3f}  (drive {row.drive:g})\n"
                             f"r = {corr:.3f}, picchi {fl:.1f} / {fsm:.1f} Hz", loc="left", fontsize=9)
                if r == 0 and col == 0:
                    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(FIG / "nodo_spettri_lineare_vs_simulato.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    df_lin = pd.DataFrame(rows)
    df_lin.to_csv(TAB / "nodo_lineare_vs_simulato.csv", index=False)
    P.close()

    # ---- markdown riassuntivo --------------------------------------------------------------------------------
    def md_table(d):
        r = [" | ".join(map(str, d.columns)), " | ".join("---" for _ in d.columns)]
        r += [" | ".join(str(v) for v in x) for x in d.itertuples(index=False)]
        return "\n".join("| " + x + " |" for x in r)

    (REP / "nodo_singolo.md").write_text(
        "# Nodo singolo: WC vs JR\n\n## Regimi per intervallo di drive\n\n" + md_table(df_reg) +
        "\n\n## Punti di Hopf (ramo ad alta attivita')\n\n" + md_table(df_hopf) +
        "\n\n## Scala temporale necessaria per alfa / gamma\n\n" + md_table(df_scale) +
        "\n\n## Spettro lineare vs simulato\n\n" + md_table(df_lin) + "\n", encoding="utf-8")
    print(f"fatto in {time.time() - t00:.0f} s")


if __name__ == "__main__":
    main()
