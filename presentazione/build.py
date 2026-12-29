"""Costruisce presentazione/intro_models_en.pptx (parte introduttiva in inglese: idea, dati, modelli, formule).

    conda run -n wholebrain --no-capture-output python presentazione/build.py

Non servono librerie per PowerPoint: pandoc crea un file vuoto valido e qui si riscrivono le slide
(forme e testi restano modificabili; le formule sono immagini, il loro sorgente e' in questo file).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import figures_en

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import connectivity  # noqa: E402
from src import versions  # noqa: E402

HERE = ROOT / "presentazione"
IMG = HERE / "img"
OUT = HERE / "intro_models_en.pptx"

NAVY, TEAL, RUST, GRAY, LIGHT, INK, WHITE = "1B2A41", "0F766E", "B4532A", "5B6472", "F3F5F8", "1F2430", "FFFFFF"
EMU = 914400
W, H = 13.333, 7.5


# ------------------------------------------------------------------ immagini
def formula(name: str, lines: list[str], size: int = 20, color: str = INK) -> Path:
    """Righe di formule LaTeX -> PNG trasparente a 300 dpi, allineate a sinistra."""
    plt.rcParams["mathtext.fontset"] = "cm"
    step = size * 2.5 / 72
    fig = plt.figure(figsize=(14, step * len(lines)))
    for i, ln in enumerate(lines):
        fig.text(0.0, 1 - (i + 0.5) / len(lines), f"${ln}$", fontsize=size, color="#" + color, va="center")
    path = IMG / f"f_{name}.png"
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def crop(name: str, src: Path, box: tuple) -> Path:
    im = Image.open(src)
    x0, y0, x1, y1 = box
    path = IMG / f"{name}.png"
    im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height))).save(path)
    return path


def fig_spectrum() -> Path:
    z = np.load(ROOT / "data/processed/lemon_ec_features.npz", allow_pickle=True)
    f, lp, ch = z["freqs"], z["log_psd"].mean(0), [str(c) for c in z["ch_names"]]
    psd = np.exp(lp)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.semilogy(f, psd, color="#C5CBD3", lw=0.6)
    for names, color, label in ((("O1", "Oz", "O2"), "#" + NAVY, "posterior (O1, Oz, O2)"),
                                (("F3", "Fz", "F4"), "#D08A2E", "frontal (F3, Fz, F4)")):
        idx = [ch.index(n) for n in names if n in ch]
        ax.semilogy(f, psd[:, idx].mean(1), color=color, lw=2.6, label=label)
    ax.set_xlabel("frequency (Hz)", fontsize=13)
    ax.set_ylabel("power (µV²/Hz), log scale", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=12)
    path = IMG / "spettro_lemon.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_data_check() -> Path:
    """Controllo dei dati puliti: topografia alfa, riproducibilita' della sincronia, matrici, epoche."""
    import mne
    z = np.load(ROOT / "data/processed/lemon_ec_features.npz", allow_pickle=True)
    f, lp, full = z["freqs"], z["log_psd"], z["imcoh_full"]
    ch = [str(c) for c in z["ch_names"]]
    rep = [connectivity.split_half_reproducibility(full[:, k])["mean"] for k in range(len(f))]
    mean = full.mean(0)
    info = mne.create_info(ch, 250.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("fsaverage_1005"))
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), gridspec_kw=dict(hspace=0.42, wspace=0.3))
    mne.viz.plot_topomap(np.exp(lp.mean(0)[f == 10][0]), info, axes=ax[0, 0], show=False, cmap="viridis")
    ax[0, 0].set_title("A  Alpha power on the scalp (10 Hz)", fontsize=12)
    ax[0, 1].plot(f, rep, color="#" + NAVY, marker="o", ms=4)
    ax[0, 1].set_ylim(0, 1)
    ax[0, 1].set_title("B  Synchrony repeats across subject halves", fontsize=12)
    ax[0, 1].set_xlabel("frequency (Hz)"); ax[0, 1].set_ylabel("correlation")
    ax[0, 2].hist(z["n_epochs"], bins=np.arange(0, 241, 10), color="#" + NAVY)
    ax[0, 2].set_title("C  Good 2 s segments per subject", fontsize=12)
    ax[0, 2].set_xlabel("segments"); ax[0, 2].set_ylabel("subjects")
    for a in (ax[0, 1], ax[0, 2]):
        a.spines[["top", "right"]].set_visible(False)
    vmax = np.percentile(mean, 99.5)
    for a, (lab, lo, hi) in zip(ax[1], (("D  Theta, 4–7 Hz", 4, 7), ("E  Alpha, 8–13 Hz", 8, 13), ("F  Beta, 14–30 Hz", 14, 30))):
        im = a.imshow(mean[(f >= lo) & (f <= hi)].mean(0), cmap="viridis", vmin=0, vmax=vmax)
        a.set_title(lab, fontsize=12); a.set_xlabel("electrode"); a.set_ylabel("electrode")
    fig.colorbar(im, ax=list(ax[1]), fraction=0.02, pad=0.02, label="imaginary coherence")
    path = IMG / "controllo_dati.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_sigmoid() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    x = np.linspace(-2, 9, 300)
    for a, th, color, lab in ((1.3, 4.0, "#" + TEAL, "excitatory"), (2.0, 3.7, "#" + GRAY, "inhibitory")):
        axes[0].plot(x, 1 / (1 + np.exp(-a * (x - th))) - 1 / (1 + np.exp(a * th)), color=color, lw=2.4, label=lab)
    axes[0].set_title("Wilson–Cowan", color="#" + TEAL, fontsize=12)
    axes[0].set_xlabel("total input")
    axes[0].set_ylabel("fraction of active neurons")
    axes[0].legend(frameon=False, fontsize=9)
    v = np.linspace(-4, 16, 300)
    axes[1].plot(v, 5.0 / (1 + np.exp(0.56 * (6.0 - v))), color="#" + RUST, lw=2.4)
    axes[1].set_title("Jansen–Rit", color="#" + RUST, fontsize=12)
    axes[1].set_xlabel("mean potential (mV)")
    axes[1].set_ylabel("spikes per second")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = IMG / "sigmoidi.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ XML delle forme
def emu(v: float) -> int:
    return int(round(v * EMU))


class Slide:
    def __init__(self, bg: str | None = None):
        self.items, self.images, self.bg, self.n = [], [], bg, 1

    def _id(self) -> int:
        self.n += 1
        return self.n

    @staticmethod
    def _xfrm(x, y, w, h, tag="a:xfrm", flip=""):
        return f'<{tag}{flip}><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></{tag}>'

    @staticmethod
    def _paras(paras, size, color, bold, align, space):
        out = []
        for p in paras:
            p = dict(t=p) if isinstance(p, str) else p
            runs = p["t"] if isinstance(p["t"], list) else [(p["t"], {})]
            sz, col = p.get("size", size), p.get("color", color)
            ppr = f'<a:pPr algn="{p.get("align", align)}"'
            if p.get("bullet"):
                ppr += f' marL="228600" indent="-228600"><a:spcAft><a:spcPts val="{space * 100}"/></a:spcAft><a:buChar char="•"/></a:pPr>'
            else:
                ppr += f'><a:spcAft><a:spcPts val="{space * 100}"/></a:spcAft><a:buNone/></a:pPr>'
            body = ""
            for text, o in runs:
                b = 1 if o.get("bold", p.get("bold", bold)) else 0
                base = ' baseline="-25000"' if o.get("sub") else ""
                body += (f'<a:r><a:rPr lang="en-US" sz="{int(o.get("size", sz) * 100)}" b="{b}"{base} dirty="0">'
                         f'<a:solidFill><a:srgbClr val="{o.get("color", col)}"/></a:solidFill></a:rPr>'
                         f'<a:t>{escape(text)}</a:t></a:r>')
            out.append(f"<a:p>{ppr}{body}</a:p>")
        return "".join(out)

    def title(self, text, color=NAVY, x=0.6, y=0.35, w=12.1, h=0.9, size=32):
        i = self._id()
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Title"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
            f'<p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:spPr>{self._xfrm(x, y, w, h)}</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0" anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
            f'{self._paras([text], size, color, True, "l", 0)}</p:txBody></p:sp>')

    def text(self, x, y, w, h, paras, size=16, color=INK, bold=False, align="l", space=8, anchor="t"):
        i = self._id()
        paras = [paras] if isinstance(paras, str) else paras
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Testo {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>{self._xfrm(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0" anchor="{anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
            f'{self._paras(paras, size, color, bold, align, space)}</p:txBody></p:sp>')

    def box(self, x, y, w, h, fill=LIGHT, shape="roundRect", paras=None, size=15, color=INK, bold=False):
        i = self._id()
        av = '<a:gd name="adj" fmla="val 8000"/>' if shape == "roundRect" else ""
        body = self._paras(paras, size, color, bold, "ctr", 2) if paras else "<a:p><a:endParaRPr lang=\"en-US\"/></a:p>"
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Forma {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>{self._xfrm(x, y, w, h)}<a:prstGeom prst="{shape}"><a:avLst>{av}</a:avLst></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="72000" rIns="72000" tIns="36000" bIns="36000" anchor="ctr"/><a:lstStyle/>{body}</p:txBody></p:sp>')

    def arrow(self, x0, y0, x1, y1, color=GRAY, end="triangle", width=2.25):
        i = self._id()
        flip = (' flipH="1"' if x1 < x0 else "") + (' flipV="1"' if y1 < y0 else "")
        self.items.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{i}" name="Freccia {i}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr>{self._xfrm(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0), flip=flip)}'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{int(width * 12700)}">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:tailEnd type="{end}" w="med" len="med"/></a:ln></p:spPr></p:cxnSp>')

    def image(self, path: Path, x, y, w=None, h=None, alt="", natural=False):
        """Inserisce l'immagine senza deformarla, dentro il riquadro w x h. natural=True: dimensione a 300 dpi (formule)."""
        iw, ih = Image.open(path).size
        if natural:
            s = min(1 / 300, (w or 99) / iw, (h or 99) / ih)
        else:
            s = min((w or 99) / iw, (h or 99) / ih)
        dw, dh = iw * s, ih * s
        if not natural and w and h:
            x, y = x + (w - dw) / 2, y + (h - dh) / 2
        i = self._id()
        rid = f"rIdImg{len(self.images) + 1}"
        self.images.append((rid, path))
        self.items.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="Immagine {i}" descr="{escape(alt or path.stem)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>{self._xfrm(x, y, dw, dh)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
        return dh

    def table(self, x, y, col_w, row_h, rows, head_colors, size=14):
        i = self._id()

        def cell(text, fill, color, bold):
            return (f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{self._paras([text], size, color, bold, "l", 0)}</a:txBody>'
                    f'<a:tcPr marL="91440" marR="91440" marT="45720" marB="45720" anchor="ctr">'
                    f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>')

        trs = ""
        for r, row in enumerate(rows):
            tcs = ""
            for c, text in enumerate(row):
                if r == 0:
                    tcs += cell(text, head_colors[c], WHITE, True)
                else:
                    tcs += cell(text, LIGHT if r % 2 else WHITE, INK, c == 0)
            trs += f'<a:tr h="{emu(row_h)}">{tcs}</a:tr>'
        grid = "".join(f'<a:gridCol w="{emu(c)}"/>' for c in col_w)
        self.items.append(
            f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="Tabella {i}"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>'
            f'{self._xfrm(x, y, sum(col_w), row_h * len(rows), tag="p:xfrm")}'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{trs}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')

    def impl(self, text, y=6.72, h=0.55):
        """Striscia in basso: come il passo e' realizzato nel codice."""
        self.box(0.6, y, 12.13, h)
        self.text(0.8, y, 11.8, h, [dict(t=[("In the code  ", {"bold": True, "color": NAVY}), (text, {})])],
                  size=12, color=GRAY, anchor="ctr", space=0)

    def xml(self) -> str:
        bg = f'<p:bg><p:bgPr><a:solidFill><a:srgbClr val="{self.bg}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>' if self.bg else ""
        return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                f'<p:cSld>{bg}<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
                f'{"".join(self.items)}</p:spTree></p:cSld></p:sld>')


def c(idx: str) -> list:
    """Testo "c" con pedice."""
    return [("c", {}), (idx, {"sub": True})]


# ------------------------------------------------------------------ slide
def build_slides() -> list[Slide]:
    figures_en.anatomy(IMG)
    figures_en.traces(IMG)
    out: list[Slide] = []

    def new(title=None, bg=None):
        s = Slide(bg)
        out.append(s)
        if title:
            s.title(title)
        return s

    # 1 ----- copertina
    s = new(bg=NAVY)
    s.title("How much does anatomy matter for explaining resting-state EEG?", color=WHITE, x=0.9, y=1.7, w=11.2, h=2.0, size=44)
    s.text(0.9, 4.1, 11, 0.5, "Wilson–Cowan and Jansen–Rit in a whole-cortex model", size=22, color="CADCF0")
    s.text(0.9, 6.0, 11, 0.8, ["Pietro Mihelj", "Computational Neuroscience · prof. D’Onofrio"], size=16, color=WHITE, space=2)

    # 2 ----- domanda
    s = new("What we want to understand")
    s.text(0.6, 1.55, 5.6, 1.9,
           "Which properties of resting-state EEG actually require our anatomical network? Does the answer change if we change the model of each piece of cortex?",
           size=22, color=NAVY, bold=True)
    s.text(0.6, 3.9, 5.6, 2.9, [
        dict(t="Resting-state EEG: electrical activity on the scalp of a person who is awake, still, with eyes closed.", bullet=True),
        dict(t="Its most visible feature is the alpha rhythm, a peak around 10 Hz, strong at the back of the head.", bullet=True),
        dict(t="A group model with an average anatomy: not a copy of any one person’s brain.", bullet=True),
    ], size=16, space=10)
    s.image(fig_spectrum(), 6.6, 1.5, 6.2, 4.9, alt="LEMON average spectrum")
    s.text(6.8, 6.5, 5.9, 0.6, "Real data: average spectrum of 140 subjects. Grey: the 61 electrodes. The 10 Hz peak is alpha.", size=12, color=GRAY)

    # 3 ----- idea
    s = new("The idea in one picture")
    steps = [("Anatomy", "who is connected to whom, and how far"), ("Network of 68 regions", "each one a model of neural populations"),
             ("From cortex to scalp", "how much each region shows on each electrode"), ("Simulated EEG spectrum", "power at each frequency, per electrode")]
    for k, (a, b) in enumerate(steps):
        x = 0.6 + k * 3.15
        s.box(x, 2.0, 2.65, 1.7, fill=LIGHT, paras=[dict(t=a, bold=True, size=18, color=NAVY), dict(t=b, size=13)])
        if k < 3:
            s.arrow(x + 2.68, 2.85, x + 3.12, 2.85)
    s.box(10.05, 4.6, 2.65, 1.2, fill=NAVY, paras=[dict(t="Real EEG", bold=True, size=18), dict(t="LEMON, eyes closed", size=13)], color=WHITE)
    s.arrow(11.37, 3.75, 11.37, 4.55)
    s.text(11.55, 3.95, 1.4, 0.4, "compare", size=13, color=GRAY)
    s.arrow(10.0, 5.2, 5.07, 5.2)
    s.arrow(5.07, 5.2, 5.07, 3.75)
    s.text(5.35, 4.65, 4.5, 0.4, "adjust a few parameters and repeat", size=13, color=GRAY)
    s.text(0.6, 6.3, 12, 0.6, [dict(t=[("Only the regional model changes: ", {}), ("Wilson–Cowan", {"color": TEAL, "bold": True}),
                                       (" or ", {}), ("Jansen–Rit", {"color": RUST, "bold": True}), (". Everything else stays identical.", {})])], size=18)

    # 4 ----- dati
    s = new("The data: eyes-closed EEG from the LEMON dataset")
    for k, (num, lab) in enumerate((("140", "healthy subjects, aged 20–35"), ("61", "scalp electrodes"),
                                    ("231", "good 2 s segments per subject (median)"), ("2–30", "Hz: the analysed band"))):
        x = 0.6 + k * 3.1
        s.box(x, 1.35, 2.8, 1.25, paras=[dict(t=num, size=32, bold=True, color=NAVY), dict(t=lab, size=12)])
    s.text(0.6, 2.85, 6.2, 0.4, "1. Cleaning, the same for everyone", size=19, bold=True, color=NAVY)
    s.text(0.6, 3.35, 6.0, 3.2, [
        dict(t="Bad channels: found after removing slow drifts, if amplitude or high-frequency noise is unusual (robust z-score above 3); rebuilt from their neighbours", bullet=True),
        dict(t="Average reference: the mean of all electrodes is subtracted from each", bullet=True),
        dict(t="1–40 Hz filter, resampled from 2500 to 250 Hz", bullet=True),
        dict(t="Eye movements: ICA splits the signal into components; those that follow the eye channel (|r| > 0.5) are removed", bullet=True),
        dict(t="Segments with swings above 150 µV rejected", bullet=True)], size=15)
    s.text(7.2, 2.85, 5.5, 0.4, "2. What we measure", size=19, bold=True, color=NAVY)
    s.text(7.2, 3.35, 5.6, 0.3, [dict(t=[("Power spectrum ", {"bold": True}), ("used to fit the model", {})])], size=13)
    s.image(formula("psd", [r"P_c(f)=\frac{2}{f_s\sum_n h_n^2}\,\left\langle\,|X_{ck}(f)|^2\right\rangle_k",
                            r"D_{fc}=\left\langle\,\log P_c(f)\right\rangle_{\mathrm{subjects}}"], 17), 7.2, 3.7, w=5.5, natural=True)
    s.text(7.2, 5.05, 5.6, 0.3, [dict(t=[("Imaginary coherence ", {"bold": True}), ("(synchrony without instantaneous mixing): held out", {})])], size=13)
    s.image(formula("imcoh", [r"S_{cd}(f)=\left\langle X_{ck}X_{dk}^{*}\right\rangle_k",
                              r"\mathrm{iC}_{cd}(f)=\frac{|\mathrm{Im}\,S_{cd}|}{\sqrt{S_{cc}\,S_{dd}}}"], 17), 7.2, 5.4, w=5.5, natural=True)
    s.impl("src/lemon.py, scripts/05_extract_lemon_features.py (MNE). X: Fourier transform of 2 s segment k with Hann window h; f = 2, 3, … 30 Hz.")

    # 5 ----- controllo dei dati
    s = new("What the cleaned data look like")
    s.image(fig_data_check(), 0.6, 1.3, 12.1, 5.35, alt="Data quality checks")
    s.text(0.6, 6.75, 12.1, 0.55, "Averages over 140 subjects. Alpha is strongest at the back of the head; synchrony is measured at every frequency and repeats well between two halves of the group, less above 25 Hz.", size=13, color=GRAY)

    # 6 ----- connettoma
    s = new("Anatomy: the connectome")
    s.image(IMG / "connectome_enigma_en.png", 0.4, 1.35, 9.1, 5.25, alt="ENIGMA connectome")
    s.text(9.8, 1.4, 3.0, 2.9, [
        dict(t=[("68 regions ", {"bold": True}), ("of cortex, 34 per hemisphere (Desikan–Killiany atlas)", {})]),
        dict(t=[("Connectome C: ", {"bold": True}), ("strength of the link between each pair of regions, from diffusion MRI; average of 207 healthy adults (ENIGMA, HCP)", {})]),
        dict(t="The strongest links are usually between nearby regions.")], size=14, space=10)
    s.text(9.8, 4.5, 3.0, 0.3, "Rescaled before use:", size=14, bold=True, color=NAVY)
    s.image(formula("norm", [r"\tilde C_{ij}=\frac{C_{ij}}{\frac{1}{68}\sum_{a,b}C_{ab}}"], 20), 9.8, 4.9, w=3.0, natural=True)
    s.text(9.8, 5.9, 3.0, 0.7, "so that on average each region receives a total weight of 1.", size=13)
    s.impl("src/anatomy.py, normalize_connectome: one single number divides the whole matrix, so differences between regions are kept.")

    # 7 ----- ritardi
    s = new("Anatomy: signals take time")
    p = crop("ritardi", IMG / "distanze_ritardi_en.png", (0.29, 0.0, 1.0, 1.0))
    s.image(p, 0.5, 1.45, 8.6, 5.1, alt="Conduction delays")
    s.image(formula("ritardo", [r"\tau_{ij}=\frac{D_{ij}}{v},\qquad v=5\ \mathrm{m/s}"], 24), 9.5, 1.9, w=3.4, natural=True)
    s.text(9.5, 3.2, 3.3, 3.3, [
        "D: distance between the centres of the two regions.",
        "v: conduction speed along the fibres, fixed.",
        "A 10 ms delay is already a tenth of a cycle for a 10 Hz oscillation: it changes how regions synchronise."], size=16, space=14)
    s.impl("src/network.py. In the frequency domain a delay is just a phase factor exp(−iωτ), so no time steps are needed.")

    # 8 ----- leadfield
    s = new("Anatomy: from cortex to electrodes")
    p = crop("leadfield", IMG / "leadfield_topografie_en.png", (0.0, 0.0, 1.0, 0.485))
    s.image(p, 0.4, 1.35, 8.3, 5.25, alt="Leadfield scalp maps")
    s.text(9.0, 1.4, 3.8, 1.8, [
        dict(t=[("Leadfield L ", {"bold": True}), ("(61 × 68): voltage reaching each electrode when a region is active. In the figure: red positive, blue negative.", {})]),
        "Each electrode sees many regions at once, so neighbours look alike even without real connections."], size=14, space=8)
    s.image(formula("lead", [r"\bar\Gamma_{cr}=\frac{1}{|V_r|}\sum_{v\in V_r}\Gamma_{cv}",
                             r"L_{cr}=\bar\Gamma_{cr}-\frac{1}{61}\sum_{d=1}^{61}\bar\Gamma_{dr}"], 18), 9.0, 3.5, w=3.8, natural=True)
    s.text(9.0, 5.2, 3.8, 1.4, "Γ: voltage from one small current source at cortex point v, perpendicular to the surface. Vᵣ: the points of region r. The second line applies the average reference.", size=13)
    s.impl("src/anatomy.py, region_leadfield: MNE forward solution on an average head (fsaverage: cortex, skull, scalp).")

    # 9 ----- massa neurale + confronto
    s = new("The building block: a neural mass")
    s.text(0.6, 1.4, 5.6, 2.3, [
        dict(t="Not single neurons, but the average activity of large excitatory and inhibitory groups in each region."),
        dict(t="The sigmoid is the nonlinear step: little input, the group is silent; a lot, it saturates."),
        dict(t="Oscillations arise from the back-and-forth between excitation and inhibition.")], size=15, space=10)
    s.image(fig_sigmoid(), 6.5, 1.25, 6.3, 2.6, alt="Sigmoids of the two models")
    s.table(0.6, 3.85, [3.3, 4.4, 4.4], 0.42, [
        ["", "Wilson–Cowan", "Jansen–Rit"],
        ["Populations per region", "2 (excitatory, inhibitory)", "3 (pyramidal and two interneuron types)"],
        ["Variables per region", "2", "6"],
        ["What travels between regions", "activity E", "pyramidal firing rate"],
        ["What the EEG sees", "E (check: E − I)", "y1 − y2"],
        ["Rhythm with standard time constants", "fast, 23–70 Hz (drive 1.5–4.9)", "about 10–11 Hz, already alpha"],
        ["How it can produce alpha", "slow circuit, or through the network", "from the local circuit"],
    ], [NAVY, TEAL, RUST], size=13)
    s.text(0.6, 7.0, 12, 0.3, "For a fair comparison the speed k is free in both. The drives P and p have different units and are not compared.", size=12, color=GRAY)

    # 10 ---- WC
    s = new("Wilson–Cowan: two populations")
    s.box(1.0, 2.7, 1.3, 1.3, fill=TEAL, shape="ellipse", paras=["E"], size=32, color=WHITE, bold=True)
    s.box(3.5, 2.7, 1.3, 1.3, fill=GRAY, shape="ellipse", paras=["I"], size=32, color=WHITE, bold=True)
    s.arrow(2.3, 3.05, 3.5, 3.05, color=TEAL)
    s.arrow(3.5, 3.65, 2.3, 3.65, color=GRAY, end="oval")
    s.text(2.3, 2.65, 1.2, 0.3, [dict(t=c("IE"))], size=15, align="ctr")
    s.text(2.3, 3.75, 1.2, 0.3, [dict(t=c("EI"))], size=15, align="ctr")
    s.text(0.9, 4.1, 1.6, 0.3, [dict(t=[("↻ ", {})] + c("EE"))], size=15, align="ctr", color=TEAL)
    s.text(3.4, 4.1, 1.6, 0.3, [dict(t=[("↻ ", {})] + c("II"))], size=15, align="ctr", color=GRAY)
    s.arrow(1.65, 1.95, 1.65, 2.65, color=NAVY)
    s.text(0.5, 1.45, 2.4, 0.4, "drive P + other regions", size=13, align="ctr", color=NAVY)
    s.text(0.6, 4.8, 4.8, 2.2, [
        "E, I: fraction of active excitatory and inhibitory neurons.",
        "c: strength of internal links. → excites, ● inhibits.",
        "P: constant external input (drive).",
        "τ = 10 ms: how slowly the group reacts."], size=14, space=6)
    s.image(formula("wc1", [
        r"dE_i=\frac{k}{\tau_E}\left[-E_i+S_E\left(c_{EE}E_i-c_{EI}I_i+P+u_i\right)\right]dt+\sigma\,dW_i",
        r"dI_i=\frac{k}{\tau_I}\left[-I_i+S_I\left(c_{IE}E_i-c_{II}I_i+Q\right)\right]dt",
        r"S(x)=\frac{1}{1+e^{-a(x-\theta)}}-\frac{1}{1+e^{a\theta}}"], 19), 5.6, 1.6, w=7.3, natural=True)
    s.text(5.7, 4.85, 7.0, 2.2, [
        dict(t="k: speed of the circuit (free). u: what arrives from other regions. σ dW: random noise.", size=14),
        dict(t=c("EE") + [(" = 12, ", {})] + c("EI") + [(" = 12, ", {})] + c("IE") + [(" = 15, ", {})] + c("II") + [(" = 3, Q = 0; thresholds θ: 4 (E), 3.7 (I); slopes a: 1.3 (E), 2 (I).", {})], size=14),
        dict(t="Wilson–Cowan values as reported in the literature, except the E → E weight: 12 instead of 16, to obtain a stable regime that oscillates.", size=14, color=TEAL)], space=10)
    s.impl("src/nodes.py. Resting states (dE = dI = 0) are found by a one-dimensional root search; the stable one with lowest activity is used. k scales the speed, not the noise.")

    # 11 ---- JR
    s = new("Jansen–Rit: three populations")
    s.box(1.0, 1.55, 3.2, 0.9, fill=LIGHT, paras=["excitatory interneurons"], size=15)
    s.box(1.0, 3.2, 3.2, 1.0, fill=RUST, paras=["pyramidal cells"], size=17, color=WHITE, bold=True)
    s.box(1.0, 4.95, 3.2, 0.9, fill=LIGHT, paras=["inhibitory interneurons"], size=15)
    s.arrow(1.9, 3.2, 1.9, 2.45, color=RUST)
    s.arrow(3.3, 2.45, 3.3, 3.2, color=RUST)
    s.arrow(1.9, 4.2, 1.9, 4.95, color=RUST)
    s.arrow(3.3, 4.95, 3.3, 4.2, color=GRAY, end="oval")
    for x, y, t in ((1.35, 2.65, "C1"), (3.45, 2.65, "C2"), (1.35, 4.4, "C3"), (3.45, 4.4, "C4")):
        s.text(x, y, 0.5, 0.3, t, size=13)
    s.arrow(0.25, 3.7, 1.0, 3.7, color=NAVY)
    s.text(0.2, 3.2, 0.8, 0.4, "p + u", size=13, color=NAVY)
    s.text(0.6, 5.95, 4.6, 0.7, ["→ excites, ● inhibits. C1…C4: number of connections between groups.",
                                "p: external input (pulses per second)."], size=12, space=2)
    s.image(formula("jr1", [
        r"dy_0=k\,y_3\,dt,\quad dy_1=k\,y_4\,dt,\quad dy_2=k\,y_5\,dt",
        r"dy_3=k\left[A a\,S(y_1-y_2)-2a\,y_3-a^2 y_0\right]dt",
        r"dy_4=k\left[A a\,(p+u_i+C_2\,S(C_1 y_0))-2a\,y_4-a^2 y_1\right]dt+Aa\,\sigma\,dW_i",
        r"dy_5=k\left[B b\,C_4\,S(C_3 y_0)-2b\,y_5-b^2 y_2\right]dt",
        r"S(v)=\frac{2e_0}{1+e^{\,r(v_0-v)}}"], 18), 5.4, 1.45, w=7.5, natural=True)
    s.text(5.5, 5.35, 7.3, 1.3, [
        dict(t="y0, y1, y2: potentials generated at the synapses (mV); y3, y4, y5: how fast they change. y1 − y2: net potential of the pyramidal cells.", size=14),
        dict(t="Standard values (Jansen & Rit 1995): A = 3.25 mV, B = 22 mV, a = 100/s, b = 50/s, C1 = 135, C2 = 108, C3 = C4 = 33.75, e0 = 2.5/s, v0 = 6 mV, r = 0.56/mV.", size=14, color=RUST)], space=8)
    s.impl("src/nodes.py. At rest y3 = y4 = y5 = 0, which leaves a single equation in y0. The noise enters only the external input p.")

    # 12 ---- regimi
    s = new("The same model can behave in different ways")
    s.image(IMG / "nodo_tracce_en.png", 0.4, 1.25, 9.2, 4.1, alt="Traces of the two nodes in three regimes")
    s.text(9.9, 1.5, 3.0, 4.1, [
        dict(t=[("Stable fixed point + noise: ", {"bold": True}), ("on its own it would stop; noise keeps it oscillating, with varying amplitude.", {})]),
        dict(t=[("Near Hopf: ", {"bold": True}), ("the threshold beyond which it oscillates on its own; oscillations die out very slowly.", {})]),
        dict(t=[("Limit cycle: ", {"bold": True}), ("oscillates on its own, with constant amplitude.", {})])], size=14, space=12)
    s.image(formula("regime", [r"\mathrm{near\ rest\ }y^{*}:\quad d\,\delta y=J\,\delta y\,dt+N\,dW,\qquad J\,v=\lambda v",
                               r"\mathrm{stable\ if\ all\ Re\,}\lambda<0;\quad \mathrm{rhythm\ at\ }f=|\mathrm{Im}\,\lambda|/2\pi;\quad \mathrm{Hopf:\ Re\,}\lambda\rightarrow 0"], 16), 0.7, 5.5, w=11.5, natural=True)
    s.impl("scripts/02_single_node.py. The project fits the model in the stable regime; J is the matrix of derivatives of the equations.")

    # 13 ---- rete
    s = new("From one region to the network")
    s.text(0.6, 1.4, 8, 0.35, "What region i receives", size=17, bold=True, color=NAVY)
    s.image(formula("rete", [r"u_i(t)=G\sum_{j=1}^{68}\tilde C_{ij}\;x^{\mathrm{out}}_j\left(t-\tau_{ij}\right)",
                             r"x^{\mathrm{out}}_j=E_j\ \ (\mathrm{WC}),\qquad x^{\mathrm{out}}_j=S\left(y_{1j}-y_{2j}\right)\ \ (\mathrm{JR})"], 20), 0.8, 1.85, w=8.0, natural=True)
    s.text(0.6, 3.6, 8, 0.35, "The whole network and its resting state", size=17, bold=True, color=NAVY)
    s.image(formula("rete2", [r"dy_i=F\left(y_i,\,u_i\right)dt+N\,dW_i,\qquad i=1,\ldots,68",
                              r"F\left(y_i^{*},\;G\sum_j\tilde C_{ij}\,x^{\mathrm{out}}(y_j^{*})\right)=0"], 20), 0.8, 4.05, w=8.0, natural=True)
    s.text(0.8, 5.7, 8.0, 0.8, "F: the regional equations of the two previous slides. y*: resting state of all regions together (delays do not matter at rest).", size=13, color=GRAY)
    s.text(9.2, 1.5, 3.6, 5.0, [
        dict(t=[("u", {"bold": True}), ("i", {"bold": True, "sub": True}), (": how much region i receives from the others.", {})]),
        dict(t=[("G: ", {"bold": True}), ("how much the connections matter overall. With G = 0 the regions are isolated.", {})]),
        dict(t=[("C̃: ", {"bold": True}), ("rescaled connectome.", {})]),
        dict(t=[("t − τ: ", {"bold": True}), ("what arrives is what region j was doing a moment earlier.", {})]),
        dict(t="G in the two models cannot be compared: what travels has different units.", color=GRAY)], size=15, space=14)
    s.impl("src/network.py. y* is found with Newton’s method, raising G step by step if needed, starting from the isolated region.")

    # 14 ---- dalla rete allo spettro
    s = new("From the network to the spectrum of each region")
    s.text(0.6, 1.35, 12, 0.35, "Small fluctuations around rest, written frequency by frequency (ω = 2πf)", size=17, bold=True, color=NAVY)
    s.image(formula("lin", [r"i\omega\,Y=J\,Y+G\,B\,K(\omega)\,C_{\mathrm{out}}\,Y+N\,\xi,\qquad K_{ij}(\omega)=\tilde C_{ij}\,e^{-i\omega\tau_{ij}}",
                            r"H(\omega)=R\left(i\omega I-J-G\,B\,K(\omega)\,C_{\mathrm{out}}\right)^{-1}N",
                            r"S_x(f)=2\,H(f)\,H(f)^{\dagger}"], 21), 0.8, 1.8, w=12.0, natural=True)
    s.text(0.6, 4.35, 6.0, 2.2, [
        dict(t="Y: fluctuations of all variables; ξ: the noise.", bullet=True),
        dict(t="J: derivatives of the regional equations.", bullet=True),
        dict(t="K: delayed connections.", bullet=True),
        dict(t="B, Cout: where coupling enters and what it carries.", bullet=True),
        dict(t="N: where noise enters. R: which variable is observed.", bullet=True)], size=15)
    s.text(7.0, 4.35, 5.7, 2.2, [
        dict(t="H(ω) says how noise turns into activity at each frequency; Sx(f) is a 68 × 68 table: power of each region and how regions vary together.", bullet=True),
        dict(t="No hours of simulated signal: one linear system per frequency.", bullet=True),
        dict(t="Valid only for small noise and a stable network. For one region it matches the full simulation (correlation ≥ 0.998 in 6 cases).", bullet=True)], size=15)
    s.impl("src/linear_spectra.py solves a 68 × 68 system instead of the full one. Stability with delays is checked (Nyquist test); unstable values are rejected.")

    # 15 ---- dalle regioni agli elettrodi
    s = new("From regions to the EEG on the electrodes")
    s.text(0.6, 1.35, 6, 0.35, "1. What electrode c records", size=17, bold=True, color=NAVY)
    s.image(formula("eeg", [r"\mathrm{EEG}_c(t)=g\sum_{i=1}^{68}L_{ci}\,x_i(t)+\varepsilon_c(t)"], 20), 0.8, 1.75, w=6.5, natural=True)
    s.text(0.6, 2.9, 6, 0.35, "2. Its spectrum", size=17, bold=True, color=NAVY)
    s.image(formula("sens", [r"S(f)=g^2\,L\,S_x(f)\,L^{\top}+b\left(I-\frac{1}{61}\mathbf{1}\mathbf{1}^{\top}\right)"], 20), 0.8, 3.3, w=6.8, natural=True)
    s.text(0.6, 4.25, 8, 0.35, "3. Seen through the same 2 s window as the data", size=17, bold=True, color=NAVY)
    s.image(formula("win", [r"\bar S(f)=\frac{\int|W(f-\nu)|^2\,S(\nu)\,d\nu}{\int|W(f-\nu)|^2\,d\nu}",
                            r"M_{fc}=\log\bar S_{cc}(f),\qquad \mathrm{iC}^{\mathrm{mod}}_{cd}(f)=\frac{|\mathrm{Im}\,\bar S_{cd}|}{\sqrt{\bar S_{cc}\,\bar S_{dd}}}"], 19), 0.8, 4.65, w=8.0, natural=True)
    s.text(8.4, 1.75, 4.4, 4.7, [
        dict(t=[("g: ", {"bold": True}), ("one gain for all electrodes (the “volume”).", {})]),
        dict(t=[("ε, b: ", {"bold": True}), ("background noise of the measurement, equal at all frequencies.", {})]),
        dict(t=[("I − 11ᵀ/61: ", {"bold": True}), ("the average reference applied to that noise.", {})]),
        dict(t=[("W: ", {"bold": True}), ("Fourier transform of the Hann window. A short window blurs sharp peaks, so the model is blurred in the same way.", {})]),
        dict(t=[("M ", {"bold": True}), ("is compared with D (fit); ", {}), ("iC", {"bold": True}), (" with the measured one (check).", {})])], size=15, space=12)
    s.impl("src/observation.py (electrodes) and src/features.py, windowed_spectrum (window).")

    # 16 ---- fit
    s = new("Fitting the model to the data")
    s.image(formula("fit", [r"\mathcal{L}=\frac{1}{61}\sum_{c}\sum_{f}w_f\left(M_{fc}-D_{fc}\right)^2,\qquad w_f\propto\frac{1}{f},\ \ \sum_f w_f=1",
                            r"\left(G,\,P,\,k\right)^{*}=\mathrm{arg\,min}_{G,P,k}\ \left[\,\min_{g,b}\ \mathcal{L}\,\right]"], 20), 0.6, 1.5, w=8.3, natural=True)
    s.text(0.6, 3.6, 8.0, 3.0, [
        dict(t="M: model spectrum. D: real spectrum, averaged over subjects. The logarithm makes ratios count, not differences.", bullet=True),
        dict(t="The 1/f weight makes low and high frequencies count similarly.", bullet=True),
        dict(t="Inner step: for each candidate, gain g and noise b are solved by least squares.", bullet=True),
        dict(t="Outer step: differential evolution (30 candidates, combined and selected), then local refinement (Nelder–Mead). With wide limits, k is scanned first.", bullet=True),
        dict(t="The result is one value per parameter, not a probability interval.", bullet=True)], size=15)
    s.box(9.1, 1.5, 3.7, 5.0)
    s.text(9.4, 1.75, 3.2, 0.4, "Only 5 free parameters", size=19, bold=True, color=NAVY)
    s.text(9.4, 2.35, 3.2, 4.0, [
        dict(t=[("G ", {"bold": True}), ("connection strength", {})]),
        dict(t=[("P or p ", {"bold": True}), ("external drive", {})]),
        dict(t=[("k ", {"bold": True}), ("circuit speed", {})]),
        dict(t=[("g ", {"bold": True}), ("gain", {})]),
        dict(t=[("b ", {"bold": True}), ("noise floor", {})]),
        dict(t="The first three describe the brain, the last two the measurement.", color=GRAY, size=14)], size=16, space=12)
    s.impl("src/fitting.py and src/observation.py, fit_gain_floor. Parameter limits keep each model in its intended regime.")

    # 17 ---- controlli
    s = new("How we avoid fooling ourselves")
    s.table(0.6, 1.4, [3.0, 4.3, 4.83], 0.69, [
        ["Check", "The question it answers", "How it is computed"],
        ["Parameter recovery", "On fake data with known values, does the fit find them? Can it tell the two models apart?", "Fit simulated spectra; compare true and found values, and the error of the two models"],
        ["Split-half", "Fitted on half of the subjects, does it work on the other half?", "Fit on D of half A; error against D of half B"],
        ["Synchrony never used in the fit", "Does the model predict the measured imaginary coherence?", "Correlation over electrode pairs at each frequency; ceiling: half A vs half B"],
        ["Fake connectomes", "With shuffled links, or links based on distance only, is the fit worse?", "p = (1 + number of fakes fitting as well) / (1 + 20 fakes)"],
        ["Altered delays", "Does it matter where the delays are?", "Refit with shuffled, equal or zero delays"],
        ["Origin of alpha", "Does the rhythm arise in single regions or from the network?", "Peak frequency with G = 0 (drive compensated), full network, no delays"],
    ], [NAVY, NAVY, NAVY], size=13)
    s.text(0.6, 6.5, 12, 0.4, "A negative result is still a result: for example, if the real anatomy did no better than a shuffled one.", size=14, color=GRAY)
    s.impl("src/nulls.py, src/fitting.py, scripts/08_recovery.py and 09_alpha_origin.py.")
    return out


# ------------------------------------------------------------------ montaggio del file
def assemble(slides: list[Slide]) -> None:
    tmp = Path(tempfile.mkdtemp())
    md = tmp / "skel.md"
    md.write_text("".join(f"# s{i}\n\nx\n\n" for i in range(len(slides))))
    subprocess.run(["pandoc", str(md), "--slide-level=1", "-o", str(tmp / "skel.pptx")], check=True)
    d = tmp / "x"
    zipfile.ZipFile(tmp / "skel.pptx").extractall(d)
    media = d / "ppt/media"
    media.mkdir(exist_ok=True)
    for n, s in enumerate(slides, 1):
        (d / f"ppt/slides/slide{n}.xml").write_text(s.xml(), encoding="utf-8")
        rels = d / f"ppt/slides/_rels/slide{n}.xml.rels"
        text = rels.read_text()
        for rid, path in s.images:
            name = f"s{n}_{rid}.png"
            shutil.copy(path, media / name)
            text = text.replace("</Relationships>",
                                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                                f'Target="../media/{name}"/></Relationships>')
        rels.write_text(text)
    ct = d / "[Content_Types].xml"
    text = ct.read_text()
    if 'Extension="png"' not in text:
        ct.write_text(text.replace("</Types>", '<Default Extension="png" ContentType="image/png"/></Types>'))
    # formato 16:9 (pandoc crea 4:3): si allargano anche le posizioni di master e layout
    pres = d / "ppt/presentation.xml"
    pres.write_text(re.sub(r"<p:sldSz[^>]*/>", f'<p:sldSz cx="{emu(W)}" cy="{emu(H)}"/>', pres.read_text()))
    k = emu(W) / 9144000
    for f in [*d.glob("ppt/slideMasters/*.xml"), *d.glob("ppt/slideLayouts/*.xml")]:
        text = re.sub(r'(<a:off x="|<a:ext cx=")(\d+)', lambda m: m.group(1) + str(int(int(m.group(2)) * k)), f.read_text())
        f.write_text(text)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(d).as_posix())
    shutil.rmtree(tmp)


if __name__ == "__main__":
    versions.keep(OUT, IMG)
    IMG.mkdir(parents=True, exist_ok=True)
    slides = build_slides()
    assemble(slides)
    print(f"{OUT} ({len(slides)} slide)")
