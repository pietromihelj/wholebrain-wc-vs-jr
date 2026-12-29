"""Controllo qualita' (QC) di UN soggetto LEMON: canali, blocchi occhi chiusi/aperti, ampiezze, spettri, alfa.

Uso (dalla radice, ambiente `wholebrain`):
    python scripts/01_qc_subject.py --subject sub-010003
Scrive: results/qc_lemon/figure/qc_<sub>_panoramica.png, qc_<sub>_spettri.png
        results/qc_lemon/tabelle/qc_<sub>_{riassunto,canali,blocchi}.csv  e  report/qc_<sub>.md

Questa NON e' la pipeline di preprocessing finale: serve a vedere se i dati sono quelli che ci aspettiamo.
Per il QC: riferimento medio sui 61 canali EEG (VEOG escluso), epoche da 2 s (un marcatore ogni 2 s),
si scarta la prima epoca di ogni blocco (transitorio di apertura/chiusura occhi).
"""
import argparse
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
INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
EC_C, EO_C = "#1f5fa6", "#c2410c"
SEQ = LinearSegmentedColormap.from_list("seq", ["#dbe7f5", "#6fa0d6", "#1f5fa6", "#08306b"])
POST = ["O1", "Oz", "O2", "PO3", "POz", "PO4", "PO7", "PO8", "P3", "Pz", "P4"]
ALPHA = (8.0, 13.0)
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def read_events(sub, sfreq):
    """Eventi di condizione da `events.tsv` (fonte affidabile: nel .vmrk i codici sono rinumerati).
    Ritorna array MNE (campione, 0, codice) con codice 210 = occhi chiusi, 200 = occhi aperti."""
    f = ROOT / "data/raw/lemon" / sub / "eeg" / f"{sub}_task-resting_events.tsv"
    df = pd.read_csv(f, sep="\t", encoding="utf-8-sig")
    df = df[df.trial_type.isin(["Stimulus/S210", "Stimulus/S200"])]
    code = df.trial_type.map({"Stimulus/S210": 210, "Stimulus/S200": 200}).to_numpy()
    return np.column_stack([np.round(df.onset.to_numpy() * sfreq).astype(int), np.zeros(len(df), int), code])


def vmrk_mapping(raw, ev_tsv_onsets):
    """Quale descrizione del .vmrk corrisponde a S210 / S200 (confronto sui tempi)."""
    ann = pd.DataFrame({"onset": raw.annotations.onset, "d": raw.annotations.description})
    out = {}
    for name, code in (("S210", 210), ("S200", 200)):
        t = ev_tsv_onsets[code]
        ds = {ann.loc[(ann.onset - x).abs().idxmin(), "d"] for x in t}
        out[name] = sorted(ds)
    return out


def find_blocks(ev, sf):
    t, code = ev[:, 0] / sf, ev[:, 2]
    blocks, start = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or code[i] != code[i - 1] or t[i] - t[i - 1] > 3.0:
            blocks.append(dict(blocco=len(blocks) + 1, condizione="EC" if code[start] == 210 else "EO",
                               inizio_s=t[start], fine_s=t[i - 1] + 2.0, n_marker=i - start, first=start))
            start = i
    return blocks


def md_table(df):
    rows = [" | ".join(map(str, df.columns)), " | ".join("---" for _ in df.columns)]
    rows += [" | ".join(str(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join("| " + r + " |" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="sub-010003")
    a = ap.parse_args()
    versions.keep(ROOT / "results/qc_lemon")
    sub = a.subject
    vhdr = ROOT / "data/raw/lemon" / sub / "eeg" / f"{sub}_task-resting_eeg.vhdr"
    for d in ("figure", "tabelle", "report"):
        (ROOT / "results/qc_lemon" / d).mkdir(parents=True, exist_ok=True)

    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    sf = raw.info["sfreq"]
    raw.set_channel_types({"VEOG": "eog"})
    eeg = raw.copy().pick("eeg")
    eeg.set_eeg_reference("average", projection=False, verbose=False)
    eeg.set_montage(mne.channels.make_standard_montage("fsaverage_1005"), verbose=False)
    ch = eeg.ch_names
    n_ch = len(ch)

    # ---- eventi e blocchi ------------------------------------------------------------------------
    ev = read_events(sub, sf)
    onsets = {c: ev[ev[:, 2] == c, 0] / sf for c in (210, 200)}
    vm = vmrk_mapping(raw, onsets)
    blocks = find_blocks(ev, sf)
    keep = np.ones(len(ev), bool)
    for b in blocks:
        keep[b["first"]] = False                      # scarta la prima epoca di ogni blocco
    ev_sel = ev[keep]
    dur = raw.n_times / sf
    df_blocks = pd.DataFrame([{k: v for k, v in b.items() if k != "first"} for b in blocks])
    df_blocks["durata_s"] = df_blocks["fine_s"] - df_blocks["inizio_s"]
    ec_tot = df_blocks.loc[df_blocks.condizione == "EC", "durata_s"].sum()
    eo_tot = df_blocks.loc[df_blocks.condizione == "EO", "durata_s"].sum()

    # ---- spettri per condizione (dati NON filtrati: si vede anche la rete a 50 Hz) -----------------
    epochs = mne.Epochs(eeg, ev_sel, {"EC": 210, "EO": 200}, tmin=0, tmax=2 - 1 / sf, baseline=None,
                        preload=True, verbose=False)
    psd, freqs = {}, None
    for c in ("EC", "EO"):
        p = epochs[c].compute_psd(method="welch", fmin=1, fmax=100, n_fft=5000, n_per_seg=5000, n_overlap=0, verbose=False)
        psd[c] = p.get_data().mean(0) * 1e12           # (n_ch, n_freq), uV^2/Hz
        freqs = p.freqs
    n_ep = {c: len(epochs[c]) for c in ("EC", "EO")}
    band = (freqs >= ALPHA[0]) & (freqs < ALPHA[1])
    alpha = {c: psd[c][:, band].mean(1) for c in psd}
    ratio = alpha["EC"] / alpha["EO"]
    ip = [ch.index(c) for c in POST]
    post = {c: psd[c][ip].mean(0) for c in psd}
    pk = {}
    for c in post:
        m = (freqs >= 7) & (freqs <= 14)
        pk[c] = freqs[m][np.argmax(post[c][m])]
    line = (freqs >= 49.5) & (freqs <= 50.5)
    side = ((freqs >= 44) & (freqs <= 46)) | ((freqs >= 54) & (freqs <= 56))
    line_ratio = {c: psd[c][:, line].mean() / psd[c][:, side].mean() for c in psd}

    # ---- ampiezze e canali anomali (filtro 1-40 Hz, 250 Hz) ---------------------------------------------
    ef = eeg.copy().filter(1.0, 40.0, verbose=False).resample(250, verbose=False)
    X = ef.get_data() * 1e6                              # uV
    std = X.std(1)
    lstd = np.log10(std)
    mad = np.median(np.abs(lstd - np.median(lstd))) * 1.4826
    z = (lstd - np.median(lstd)) / mad
    flag_amp = np.abs(z) > 3.0
    hfm = (freqs >= 60) & (freqs <= 95)
    lhf = np.log10(0.5 * (psd["EC"][:, hfm].mean(1) + psd["EO"][:, hfm].mean(1)))   # rumore ad alta frequenza (muscolo, contatto)
    z_hf = (lhf - np.median(lhf)) / (np.median(np.abs(lhf - np.median(lhf))) * 1.4826)
    flag_hf = z_hf > 3.0
    flag = flag_amp | flag_hf
    ev_f = read_events(sub, ef.info["sfreq"])
    blocks_f = find_blocks(ev_f, ef.info["sfreq"])
    keep_f = np.ones(len(ev_f), bool)
    for b in blocks_f:
        keep_f[b["first"]] = False
    s0 = ev_f[keep_f, 0] - ef.first_samp
    codes = ev_f[keep_f, 2]
    L = int(2 * ef.info["sfreq"])
    ok = s0 + L <= X.shape[1]
    ptp = np.array([np.ptp(X[:, s:s + L], axis=1) for s in s0[ok]])   # (n_ep, n_ch)
    cod = codes[ok]
    thr = 150.0
    bad_ep = (ptp > thr).any(1)
    frac_bad = {c: float(bad_ep[cod == v].mean()) for c, v in (("EC", 210), ("EO", 200))}
    exceed = (ptp > thr).mean(0)

    # AFz: e' un normale canale registrato o la massa?
    iafz = ch.index("AFz")
    nb = [ch.index(c) for c in ("AF3", "AF4", "Fz")]
    afz_corr = float(np.corrcoef(X[iafz], X[nb].mean(0))[0, 1])
    afz_std_ratio = float(std[iafz] / np.median(std[nb]))

    # ---- tabelle ----------------------------------------------------------------------------------
    df_ch = pd.DataFrame({"canale": ch, "std_uV_1-40Hz": std.round(2), "z_robusto_log_std": z.round(2), "z_robusto_60-95Hz": z_hf.round(2), "anomalo": flag,
                          "frac_epoche_p2p>150uV": exceed.round(3),
                          "alfa_EC_uV2_Hz": alpha["EC"].round(3), "alfa_EO_uV2_Hz": alpha["EO"].round(3),
                          "rapporto_alfa_EC_su_EO": ratio.round(2)})
    summ = [
        ("soggetto", sub),
        ("canali EEG (VEOG escluso)", n_ch),
        ("descrizione nel .vmrk di S210 / S200", f"{vm['S210']} / {vm['S200']}"),
        ("frequenza di campionamento (Hz)", sf),
        ("durata registrazione (s)", round(dur, 1)),
        ("blocchi EC / EO", f"{(df_blocks.condizione == 'EC').sum()} / {(df_blocks.condizione == 'EO').sum()}"),
        ("primo blocco", df_blocks.condizione.iloc[0]),
        ("durata totale EC / EO (s)", f"{ec_tot:.0f} / {eo_tot:.0f}"),
        ("epoche da 2 s usate EC / EO", f"{n_ep['EC']} / {n_ep['EO']}"),
        ("canali anomali per ampiezza 1-40 Hz (|z|>3)", ", ".join(np.array(ch)[flag_amp]) or "nessuno"),
        ("canali anomali per rumore 60-95 Hz (z>3)", ", ".join(np.array(ch)[flag_hf]) or "nessuno"),
        ("ampiezza mediana canali, std 1-40 Hz (uV)", round(float(np.median(std)), 1)),
        ("epoche con p2p>150 uV, EC / EO", f"{100 * frac_bad['EC']:.1f}% / {100 * frac_bad['EO']:.1f}%"),
        ("picco alfa posteriore EC / EO (Hz)", f"{pk['EC']:.1f} / {pk['EO']:.1f}"),
        ("potenza alfa posteriore EC / EO (uV^2/Hz)", f"{post['EC'][(freqs >= 8) & (freqs < 13)].mean():.2f} / {post['EO'][(freqs >= 8) & (freqs < 13)].mean():.2f}"),
        ("rapporto alfa EC/EO, media canali posteriori", round(float(alpha['EC'][ip].mean() / alpha['EO'][ip].mean()), 2)),
        ("rete 50 Hz / fondo vicino, EC (mediana canali)", round(float(np.median([psd['EC'][i][line].mean() / psd['EC'][i][side].mean() for i in range(n_ch)])), 2)),
        ("AFz: correlazione con media(AF3,AF4,Fz)", round(afz_corr, 2)),
        ("AFz: std / std mediana dei vicini", round(afz_std_ratio, 2)),
    ]
    df_sum = pd.DataFrame(summ, columns=["misura", "valore"])
    T = ROOT / "results/qc_lemon/tabelle"
    df_sum.to_csv(T / f"qc_{sub}_riassunto.csv", index=False)
    df_ch.to_csv(T / f"qc_{sub}_canali.csv", index=False)
    df_blocks.round(2).to_csv(T / f"qc_{sub}_blocchi.csv", index=False)
    (T.parent / "report" / f"qc_{sub}.md").write_text("# QC " + sub + "\n\n" + md_table(df_sum) + "\n\n## Blocchi\n\n" +
                                    md_table(df_blocks.round(1)) + "\n", encoding="utf-8")
    print(df_sum.to_string(index=False))

    # ---- figura 1: panoramica ---------------------------------------------------------------------
    F = ROOT / "results/qc_lemon/figure"
    fig = plt.figure(figsize=(14, 9), facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.45, 1.6, 1.4], hspace=0.55, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    for _, b in df_blocks.iterrows():
        ax.barh(0, b.durata_s, left=b.inizio_s, color=EC_C if b.condizione == "EC" else EO_C, edgecolor="white", height=0.8)
    ax.set_yticks([]); ax.set_xlim(0, dur); ax.set_xlabel("tempo (s)", fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("A  Blocchi della registrazione (blu = occhi chiusi, arancio = occhi aperti)", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[1, :])
    t0 = df_blocks.inizio_s.iloc[1]
    names = ["Fp1", "Fz", "Cz", "Pz", "O1", "Oz"]
    i0, i1 = int((t0 - 10) * 250), int((t0 + 10) * 250)
    tt = np.arange(i0, i1) / 250 - t0
    for k, n in enumerate(names):
        ax.plot(tt, X[ch.index(n), i0:i1] - 150 * k, color=INK, lw=0.7)
        ax.text(-10.2, -150 * k, n, ha="right", va="center", fontsize=9, color=MUTED)
    ax.axvline(0, color=EO_C, lw=1.5); ax.axvspan(-10, 0, color=EC_C, alpha=0.06, lw=0); ax.axvspan(0, 10, color=EO_C, alpha=0.06, lw=0)
    ax.set_yticks([]); ax.set_xlim(-10, 10); ax.set_xlabel("secondi dall'apertura degli occhi", fontsize=9)
    ax.plot([8.5, 8.5], [-770, -620], color=INK, lw=2); ax.text(8.6, -695, "150 µV", fontsize=8, va="center")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("B  Segnale grezzo (filtrato 1–40 Hz, riferimento medio) attorno al passaggio occhi chiusi → aperti", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[2, 0])
    o = np.argsort(std)
    ax.bar(range(n_ch), std[o], color=[EO_C if flag[i] else EC_C for i in o], width=0.8)
    ax.set_xticks(range(n_ch)); ax.set_xticklabels(np.array(ch)[o], rotation=90, fontsize=6)
    ax.set_ylabel("deviazione standard (µV)", fontsize=9); clean(ax)
    ax.set_title("C  Ampiezza per canale (arancio = anomalo)", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[2, 1])
    ax.hist(ptp.max(1), bins=40, color="#6fa0d6", edgecolor="white")
    ax.axvline(thr, color=EO_C, lw=1.5, ls="--")
    ax.text(thr + 3, ax.get_ylim()[1] * 0.9, f"soglia {thr:.0f} µV", color=EO_C, fontsize=9)
    ax.set_xlabel("massimo picco-picco tra i canali, per epoca da 2 s (µV)", fontsize=9); ax.set_ylabel("numero di epoche", fontsize=9); clean(ax)
    ax.set_title("D  Epoche con artefatti grandi", loc="left", fontsize=11)
    fig.savefig(F / f"qc_{sub}_panoramica.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- figura 2: spettri e topografie -------------------------------------------------------------
    fig = plt.figure(figsize=(14, 8.2), facecolor="white")
    gs = fig.add_gridspec(2, 6, hspace=0.38, wspace=0.6)
    ax = fig.add_subplot(gs[0, :3])
    ax.loglog(freqs, post["EC"], color=EC_C, lw=2, label=f"occhi chiusi (picco {pk['EC']:.1f} Hz)")
    ax.loglog(freqs, post["EO"], color=EO_C, lw=2, label=f"occhi aperti (picco {pk['EO']:.1f} Hz)")
    ax.axvspan(*ALPHA, color=MUTED, alpha=0.12, lw=0); ax.axvline(50, color=MUTED, lw=0.8, ls=":")
    ax.text(50, ax.get_ylim()[1], " rete 50 Hz", fontsize=8, color=MUTED, va="top")
    ax.set_xlabel("frequenza (Hz)", fontsize=9); ax.set_ylabel("PSD (µV²/Hz)", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower left"); clean(ax)
    ax.set_title("A  Spettro dei canali posteriori (O, PO, P)", loc="left", fontsize=11)
    ax = fig.add_subplot(gs[0, 3:])
    for i in range(n_ch):
        ax.loglog(freqs, psd["EC"][i], color=EO_C if flag[i] else "#9fb6d1", lw=1.4 if flag[i] else 0.6, alpha=1 if flag[i] else 0.7)
    ax.set_xlabel("frequenza (Hz)", fontsize=9); ax.set_ylabel("PSD (µV²/Hz)", fontsize=9); clean(ax)
    ax.set_title("B  Tutti i canali, occhi chiusi (arancio = anomali)", loc="left", fontsize=11)

    lo = np.log10(np.concatenate([alpha["EC"], alpha["EO"]]))
    vmin, vmax = lo.min(), lo.max()
    rr = np.log2(ratio); rm = np.abs(rr).max()
    panels = [("C  Alfa occhi chiusi (log10 µV²/Hz)", np.log10(alpha["EC"]), SEQ, (vmin, vmax)),
              ("D  Alfa occhi aperti (log10 µV²/Hz)", np.log10(alpha["EO"]), SEQ, (vmin, vmax)),
              ("E  Rapporto EC/EO (log2; 0 = uguale)", rr, "RdBu_r", (-rm, rm))]
    for k, (title, v, cm, vl) in enumerate(panels):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        im, _ = mne.viz.plot_topomap(v, eeg.info, axes=ax, show=False, cmap=cm, vlim=vl, contours=0, sensors=True, res=96, extrapolate="head")
        ax.set_title(title, fontsize=10)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=0)
    fig.savefig(F / f"qc_{sub}_spettri.png", dpi=160, bbox_inches="tight", facecolor="white")
    print("figure:", F / f"qc_{sub}_panoramica.png", F / f"qc_{sub}_spettri.png")


if __name__ == "__main__":
    main()
