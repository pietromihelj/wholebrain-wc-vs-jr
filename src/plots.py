"""Figure ESPLICATIVE: ogni figura ha un titolo che dice cosa mostra e una didascalia "Come leggerla" che dice cosa guardare.

Nessun calcolo scientifico qui: le funzioni ricevono risultati gia' calcolati (da `scripts/06_fit_baseline.py`) o,
per le figure di principio (schema del modello, nodo singolo), chiamano `nodes.py`. Regole del progetto: ogni termine
tecnico va spiegato in parole semplici; categorie anatomia / dinamica / osservazione con colori distinti.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e8ec"
C_ANAT, C_DYN, C_OBS = "#2f7d5b", "#1f5fa6", "#c2410c"          # anatomia / dinamica / osservazione
C_DATA, C_MODEL = "#8aa4c4", "#c2410c"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.titlesize": 10.5, "axes.titleweight": "bold"})


def _clean(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def _finish(fig, path, title: str, caption: str, width: int = 150):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.995)
    fig.text(0.01, 0.005, "Come leggerla: " + "\n".join(textwrap.wrap(caption, width)), ha="left", va="bottom",
             fontsize=8.8, color=MUTED)
    n_lines = caption.count(" ") // 22 + 2
    fig.tight_layout(rect=(0, min(0.30, 0.035 * n_lines + 0.04), 1, 0.965))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------
def fig_model_scheme(path):
    """Schema del modello: cosa entra, cosa si calcola, cosa si confronta, e quali parametri sono liberi."""
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.set_xlim(0, 14); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, color, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=color, ec="none", alpha=0.14))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc="none", ec=color, lw=1.6))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=color)
        ax.text(x + w / 2, y + h - 0.78, body, ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))

    box(0.2, 3.0, 3.3, 1.9, C_ANAT, "Anatomia (fissa)", "connettoma C (68×68): chi e' collegato\ncon chi e quanto\ndistanze D → ritardi = D / v (v = 5 m/s)")
    box(4.1, 3.0, 3.5, 1.9, C_DYN, "Dinamica (68 nodi)", "ogni regione = un nodo WC o JR\nche evolve da solo e in piu' riceve\nG · Σ_j C_ij · (uscita di j, in ritardo)\nliberi: G, drive, scala temporale")
    box(8.2, 3.0, 2.8, 1.9, C_OBS, "Osservazione", "EEG_c = g · Σ_i L_ci · x_i + fondo\nL = leadfield 61×68 (fisso)\nliberi: guadagno g, fondo")
    box(11.5, 3.0, 2.3, 1.9, MUTED, "Feature", "log-spettro per canale\n2–30 Hz (pesi 1/f)\n+ connettivita'\nimmaginaria (alfa)")
    arrow(3.55, 3.95, 4.05, 3.95); arrow(7.65, 3.95, 8.15, 3.95); arrow(11.05, 3.95, 11.45, 3.95)
    box(4.1, 0.35, 5.0, 1.9, MUTED, "Confronto con l'EEG vero (LEMON, occhi chiusi)",
        "FIT: si cambiano i 5 parametri finche' il log-spettro del modello\nsomiglia a quello vero.  VALIDAZIONE: la connettivita' (non fittata)\nse la topografia prevista coincide con quella misurata.")
    arrow(12.6, 2.95, 9.15, 2.1)
    ax.text(0.2, 2.0, "Verde = vincoli anatomici (non si fittano)\nBlu = dinamica del cervello (si fittano)\nArancio = modello di misura dell'EEG (si fittano)",
            fontsize=8.8, color=INK, va="top", linespacing=1.5)
    _finish(fig, path, "Il modello in una figura: dalla rete di regioni all'EEG che confrontiamo con i dati",
            "da sinistra a destra, il modello prende l'anatomia (che non tocchiamo), la fa evolvere nel tempo con un nodo WC o JR, la proietta sullo scalpo "
            "con il leadfield e ne ricava lo spettro. Solo i cinque parametri (blu e arancio) vengono cambiati dal fit; tutto il resto e' fisso e dichiarato.")


def fig_single_node(path):
    """Dove sta il picco di ciascun nodo isolato (spettro lineare): WC con due scale temporali e JR."""
    from .nodes import JansenRit, WilsonCowan
    f = np.arange(1.0, 60.01, 0.25)
    cases = [("WC, scala temporale 1 (costanti standard 10 ms)", WilsonCowan(P=2.0, sigma=1.0, time_scale=1.0), "#1f5fa6"),
             ("WC, scala temporale 0,3 (nodo piu' lento)", WilsonCowan(P=2.0, sigma=1.0, time_scale=0.3), "#6fa0d6"),
             ("JR, parametri standard", JansenRit(p=400.0, sigma=1.0, time_scale=0.9), "#c2410c")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for label, node, col in cases:
        p = node.linear_psd(f)
        pk = f[np.argmax(p)]
        ax[0].semilogy(f, p / p.max(), color=col, lw=2, label=f"{label}: picco {pk:.1f} Hz")
        ax[1].plot(f, p / p.max(), color=col, lw=2)
    ax[0].axvspan(8, 13, color=MUTED, alpha=0.15, lw=0); ax[1].axvspan(8, 13, color=MUTED, alpha=0.15, lw=0)
    ax[0].set_ylim(1e-6, 2); ax[0].set_xlabel("frequenza (Hz)"); ax[0].set_ylabel("potenza relativa al picco (scala log)")
    ax[1].set_xlabel("frequenza (Hz)"); ax[1].set_ylabel("potenza relativa al picco (scala lineare)")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower left"); ax[0].set_title("A  Spettro di UN nodo isolato (scala log)")
    ax[1].set_title("B  Lo stesso, scala lineare (si vede la larghezza del picco)")
    _clean(ax[0]); _clean(ax[1])
    _finish(fig, path, "Cosa fa un nodo da solo: Wilson–Cowan e Jansen–Rit non oscillano alla stessa frequenza",
            "la fascia grigia e' l'alfa (8–13 Hz). Con le costanti temporali standard WC risuona molto sopra l'alfa; per portarlo li' bisogna rallentarlo "
            "(scala temporale piu' bassa). JR ha gia' il picco nell'alfa. Per questo il confronto tra i due nodi richiede la scala temporale libera.")


# ----------------------------------------------------------------------------------------------
def fig_spectrum_fit(path, freqs, target_log, model_log, weights, ch_names=None, title_extra=""):
    """Spettro vero vs modello: curve per canale, residui per canale e frequenza, pesi del fit."""
    freqs = np.asarray(freqs)
    nf, nc = target_log.shape
    res = model_log - target_log
    fig = plt.figure(figsize=(14, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.6, 1], width_ratios=[1.3, 1.3, 0.9], hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(gs[0, :2])
    for c in range(nc):
        ax.plot(freqs, np.exp(target_log[:, c]), color=C_DATA, lw=0.7, alpha=0.8)
        ax.plot(freqs, np.exp(model_log[:, c]), color=C_MODEL, lw=0.7, ls="--", alpha=0.8)
    ax.plot(freqs, np.exp(target_log).mean(1), color=C_DATA, lw=2.6, label="dati (azzurro) — media sui canali")
    ax.plot(freqs, np.exp(model_log).mean(1), color=C_MODEL, lw=2.6, ls="--", label="modello (arancio) — media sui canali")
    ax.set_yscale("log"); ax.set_xlabel("frequenza (Hz)"); ax.set_ylabel("potenza (unita' del dato)")
    ax.axvspan(8, 13, color=MUTED, alpha=0.12, lw=0); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("A  Spettro per canale: dati vs modello"); _clean(ax)
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(res.T, aspect="auto", cmap="RdBu_r", vmin=-np.abs(res).max(), vmax=np.abs(res).max(),
                   extent=[freqs[0], freqs[-1], nc, 0])
    ax.set_xlabel("frequenza (Hz)"); ax.set_ylabel("canale"); ax.set_title("B  Errore (log) modello − dati")
    cb = fig.colorbar(im, ax=ax, fraction=0.05); cb.set_label("log(modello/dati)\n>0: modello troppo alto", fontsize=8)
    ax = fig.add_subplot(gs[1, :2])
    ax.bar(freqs, weights / weights.max(), width=0.8, color=C_DYN, alpha=0.8)
    ax.set_xlabel("frequenza (Hz)"); ax.set_ylabel("peso relativo nel fit"); ax.set_title("C  Quanto conta ogni frequenza (peso 1/f)"); _clean(ax)
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(freqs, np.sqrt((res ** 2).mean(1)), color=C_MODEL, lw=2)
    ax.set_xlabel("frequenza (Hz)"); ax.set_ylabel("errore tipico (log)"); ax.set_title("D  Errore per frequenza"); _clean(ax)
    loss = float((weights[:, None] * res ** 2).sum() / nc)
    _finish(fig, path, f"Il fit dello spettro: il modello riproduce la forma dello spettro EEG?  {title_extra}",
            f"A: ogni linea e' un canale; sovrapposte vuol dire fit buono (la fascia grigia e' l'alfa). B: dove e come sbaglia: rosso = il modello e' troppo alto, "
            f"blu = troppo basso; una banda di colore uniforme sarebbe un errore sistematico, non rumore. C: la loss pesa di piu' le basse frequenze (1/f), cosi' beta non domina. "
            f"D: errore per frequenza. Loss finale = {loss:.4f} (errore quadratico medio sul log-spettro; 0 = perfetto, ~0,02 = rumore di stima di uno spettro reale).")


def fig_connectivity(path, conn_data, conn_model, ch_names=None, ceiling=None, null_pearson: dict | None = None, band="alfa"):
    """Connettivita' immaginaria: dati, modello, scatter, e confronto con il tetto split-half e i null."""
    from scipy.stats import pearsonr
    a = conn_data[np.triu_indices_from(conn_data, 1)]
    b = conn_model[np.triu_indices_from(conn_model, 1)]
    r = pearsonr(a, b)[0]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    vmax = max(conn_data.max(), conn_model.max())
    for k, (M, t) in enumerate(((conn_data, "A  Dati (misurata)"), (conn_model, "B  Modello (predetta)"))):
        im = ax[k].imshow(M, cmap="viridis", vmin=0, vmax=vmax)
        ax[k].set_title(t); ax[k].set_xlabel("canale"); ax[k].set_ylabel("canale")
        fig.colorbar(im, ax=ax[k], fraction=0.046, label="|coerenza immaginaria|")
    ax[2].scatter(a, b, s=6, color=C_MODEL, alpha=0.45)
    ax[2].set_xlabel("dati"); ax[2].set_ylabel("modello"); ax[2].set_title(f"C  Una coppia di canali = un punto\n r = {r:.2f}"); _clean(ax[2])
    names, vals, cols = ["modello\nvs dati"], [r], [C_MODEL]
    if ceiling is not None:
        names.append("dati A\nvs dati B\n(tetto)"); vals.append(ceiling); cols.append(MUTED)
    for k, v in (null_pearson or {}).items():
        names.append(k.replace(" ", "\n", 1)); vals.append(v); cols.append(C_DATA)
    ax[3].bar(range(len(vals)), vals, color=cols); ax[3].set_xticks(range(len(vals))); ax[3].set_xticklabels(names, fontsize=7.5)
    ax[3].set_ylabel("correlazione della topografia (Pearson)"); ax[3].axhline(0, color=INK, lw=0.6); ax[3].set_title("D  Quanto somiglia?"); _clean(ax[3])
    _finish(fig, path, f"Validazione: il modello prevede QUALI coppie di canali sono connesse? (coerenza immaginaria, banda {band})",
            "questa connettivita' NON e' stata usata per il fit: e' un test indipendente. A e B: matrice canale×canale (piu' chiaro = piu' connessi); se il modello ha capito "
            "la struttura, le due matrici si somigliano. C: ogni punto e' una coppia di canali; i punti allineati su una diagonale = buona previsione. "
            "D: il tetto (dati meta' A contro dati meta' B) e' il massimo ragionevole: nessun modello puo' fare meglio dei dati contro se stessi. "
            "Il livello assoluto non si confronta (dipende dal fondo), solo la topografia.")


def fig_connectivity_by_freq(path, freqs, model_r, ceiling_r):
    """Somiglianza modello-dati della sincronia, frequenza per frequenza, contro il tetto dei dati."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(freqs, ceiling_r, color=MUTED, lw=2, label="tetto: dati metà A contro dati metà B")
    ax.plot(freqs, model_r, color=C_MODEL, lw=2.4, marker="o", ms=4, label="modello contro dati")
    ax.axvspan(8, 13, color=MUTED, alpha=0.12, lw=0)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("frequenza (Hz)"); ax.set_ylabel("correlazione della topografia (Pearson)")
    ax.legend(frameon=False); _clean(ax)
    _finish(fig, path, "La sincronia tra elettrodi a tutte le frequenze (non usata nel fit)",
            "a ogni frequenza si chiede se le coppie di elettrodi più sincrone nei dati lo sono anche nel modello. "
            "Più la linea è vicina al tetto, meglio è. La fascia grigia è l'alfa.")


def fig_exploration(path, explored: dict, theta: dict):
    """Allontanamento dal minimo: loss e frequenza del picco in funzione di ciascun parametro; limiti dove lo stato cambia."""
    keys = [k for k in ("G", "drive", "time_scale", "gamma") if k in explored]
    names = dict(G="G: forza dell'accoppiamento", drive="drive: spinta media in ingresso", time_scale="scala temporale (1 = costanti standard)", gamma="gamma: pendenza del gradiente")
    fig, ax = plt.subplots(2, len(keys), figsize=(4.6 * len(keys), 8.4), squeeze=False)
    state_cols = {}
    palette = ["#2f7d5b", "#1f5fa6", "#c2410c", "#7b3fa0", "#b8860b", "#6b7785"]
    for j, k in enumerate(keys):
        rows = []
        for d in (+1, -1):
            if d in explored[k]:
                rows += explored[k][d]["rows"]
        rows = sorted(rows, key=lambda r: r["value"])
        v = np.array([r["value"] for r in rows]); loss = np.array([r["loss"] for r in rows])
        for r in rows:
            state_cols.setdefault(tuple(r["state"]), palette[len(state_cols) % len(palette)])
        ax[0, j].plot(v, loss, color=INK, lw=1)
        ax[0, j].scatter(v, loss, c=[state_cols[tuple(r["state"])] for r in rows], s=26, zorder=3)
        ax[0, j].axvline(theta[k], color=INK, ls=":", lw=1)
        pk = np.array([r.get("peak_hz", np.nan) for r in rows], float)
        ax[1, j].plot(v, pk, color=INK, lw=1)
        ax[1, j].scatter(v, pk, c=[state_cols[tuple(r["state"])] for r in rows], s=26, zorder=3)
        ax[1, j].axvline(theta[k], color=INK, ls=":", lw=1)
        for d in (+1, -1):
            lim = explored[k].get(d, {}).get("limit")
            if lim:
                for a in (ax[0, j], ax[1, j]):
                    a.axvline(lim["value"], color="#b91c1c", ls="--", lw=1.4)
                ax[0, j].text(lim["value"], ax[0, j].get_ylim()[1], f" limite\n {lim['value']:.3g}", color="#b91c1c", fontsize=8, va="top")
        ax[0, j].set_title(names[k], fontsize=9.5); ax[0, j].set_ylabel("loss (errore del fit)" if j == 0 else "")
        ax[1, j].set_xlabel("valore del parametro"); ax[1, j].set_ylabel("picco dello spettro (Hz)" if j == 0 else "")
        ax[0, j].set_yscale("log"); _clean(ax[0, j]); _clean(ax[1, j])
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"{s[0]}, picco in {s[1]}") for s, c in state_cols.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.16), fontsize=8, frameon=False, ncol=2)
    _finish(fig, path, "Quanto si puo' muovere ogni parametro prima che il modello cambi stato",
            "si parte dal minimo (linea tratteggiata nera) e ci si allontana passo passo, riottimizzando gli altri parametri a ogni passo. Il colore dei punti e' lo "
            "STATO del modello (regime + banda in cui cade il picco). Le righe rosse sono i limiti: il valore al quale lo stato cambia (per esempio la rete diventa instabile "
            "o il picco esce dall'alfa). Sopra: la loss; sotto: dove sta il picco. Una loss piatta lungo un parametro vuol dire che i dati non lo vincolano (non identificabile).")


def fig_nulls(path, table: list[dict], noise_loss: float | None = None):
    """Null/ablazioni: loss di ogni variante (rifittata) e correlazione di connettivita'."""
    names = [r["nome"] for r in table]
    loss = np.array([r["loss"] for r in table], float)
    conn = np.array([r.get("conn_pearson", np.nan) for r in table], float)
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.55 * len(names) + 3.2))
    y = np.arange(len(names))
    ax[0].barh(y, loss, color=[C_MODEL if n == names[0] else C_DATA for n in names])
    ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=8.5); ax[0].invert_yaxis(); ax[0].set_xscale("log")
    ax[0].set_xlabel("loss dello spettro dopo il rifit (piu' basso = meglio)")
    if noise_loss:
        ax[0].axvline(noise_loss, color=INK, ls="--", lw=1.2); ax[0].text(noise_loss, -0.7, " rumore split-half", fontsize=8)
    ax[0].set_title("A  Lo spettro distingue il modello dai null?"); _clean(ax[0])
    ax[1].barh(y, conn, color=[C_MODEL if n == names[0] else C_DATA for n in names])
    ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].invert_yaxis(); ax[1].set_xlabel("correlazione della connettivita' con i dati")
    ax[1].set_title("B  E la connettivita' (non fittata)?"); _clean(ax[1])
    _finish(fig, path, "Cosa serve davvero: modello completo contro versioni a cui manca un ingrediente",
            "ogni riga e' il modello a cui e' stato tolto o rimescolato UN ingrediente (connettoma, ritardi, accoppiamento), poi rifittato con lo stesso budget. "
            "A: se la barra del null e' simile a quella del modello vero, lo spettro da solo NON distingue i due (l'ingrediente non serve per lo spettro); la linea tratteggiata e' "
            "il livello di rumore: differenze sotto la linea non sono interpretabili. B: la connettivita' puo' distinguere dove lo spettro non riesce; con G=0 e' zero per costruzione, "
            "quindi li' non e' una prova.")


def fig_recovery(path, rows: list[dict]):
    """Parametri veri vs stimati (recovery)."""
    keys = [("G", "true_G", "est_G"), ("drive", "true_drive", "est_drive"), ("scala temporale", "true_ts", "est_ts")]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for a, (n, kt, ke) in zip(ax, keys):
        t = np.array([r[kt] for r in rows]); e = np.array([r[ke] for r in rows])
        lim = [min(t.min(), e.min()) * 0.9, max(t.max(), e.max()) * 1.1]
        a.plot(lim, lim, color=MUTED, ls="--", lw=1); a.scatter(t, e, color=C_MODEL, s=40, zorder=3)
        a.set_xlabel(f"{n}: valore vero"); a.set_ylabel("valore recuperato dal fit"); a.set_title(n); _clean(a)
    _finish(fig, path, "Recovery: se generiamo dati con parametri noti, il fit li ritrova?",
            "sulla linea tratteggiata = il fit ritrova il valore vero. Punti lontani dalla linea = quel parametro non e' recuperabile dallo spettro (non identificabile): "
            "e' il limite da dichiarare prima di interpretare i dati veri.")


def fig_split_half(path, subject_log_psd, freqs, loss_ceiling: dict | None = None):
    """Variabilita' tra soggetti e tetto split-half dello spettro."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    m = subject_log_psd.mean(axis=2)                     # (soggetti, freq): media sui canali
    for s in range(m.shape[0]):
        ax[0].plot(freqs, np.exp(m[s]), color=C_DATA, lw=0.6, alpha=0.6)
    ax[0].plot(freqs, np.exp(m.mean(0)), color=C_MODEL, lw=2.5)
    ax[0].set_yscale("log"); ax[0].set_xlabel("frequenza (Hz)"); ax[0].set_ylabel("potenza"); ax[0].set_title("A  Un soggetto = una linea azzurra"); _clean(ax[0])
    if loss_ceiling is not None:
        ax[1].hist(loss_ceiling["losses"], bins=20, color=C_DATA)
        ax[1].axvline(loss_ceiling["mean"], color=C_MODEL, lw=2)
        ax[1].set_xlabel("distanza tra le medie delle due meta' dei soggetti"); ax[1].set_ylabel("ripetizioni"); ax[1].set_title("B  Il rumore irriducibile dei dati"); _clean(ax[1])
    _finish(fig, path, "Quanto sono stabili i dati: il pavimento sotto il quale nessun modello puo' scendere",
            "A: i soggetti differiscono tra loro; la linea arancio e' la media di gruppo che fittiamo. B: dividendo a caso i soggetti in due meta' e confrontando le due medie "
            "si ottiene la differenza dovuta solo al campionamento; un modello con loss simile a questo valore spiega i dati quanto i dati spiegano se stessi.")
