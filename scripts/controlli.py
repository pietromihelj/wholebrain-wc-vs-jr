"""Fase `controlli`: il codice fa cio' che deve? Parte fasulla della sincronia, formula contro simulazione, letture
del nodo, recupero su dati finti. Sono controlli del CODICE: nessuna conclusione scientifica."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import confronto, esperimento  # noqa: E402
from src.anatomia import carica  # noqa: E402
from src.dati import divisione, finti  # noqa: E402
from src.figure import controlli as fig  # noqa: E402
from src.misure import sincronia, spettro  # noqa: E402
from src.modello import simulazione  # noqa: E402
from src.modello.rete import Rete  # noqa: E402
from src.utili.contesto import da_riga_di_comando, unisci  # noqa: E402
from src.utili.esecuzioni import impronta  # noqa: E402


def parte_fasulla(seed: int = 69) -> list:
    """Due segnali con sola componente comune reale (sincronia vera nulla): |Im C| misurato contro la formula."""
    rng = np.random.default_rng(seed)
    righe = []
    for re in (0.0, 0.9):
        for n in (30, 100, 300):
            z = (rng.standard_normal((2000, 2, n)) + 1j * rng.standard_normal((2000, 2, n))) / np.sqrt(2)
            a, b = z[:, 0], re * z[:, 0] + np.sqrt(1 - re ** 2) * z[:, 1]
            c = (a * b.conj()).sum(1) / np.sqrt((abs(a) ** 2).sum(1) * (abs(b) ** 2).sum(1))
            righe.append(dict(re=re, epoche=n, misurato=float(np.abs(c.imag).mean()), formula=float(sincronia.parte_fasulla(re, n))))
    for r in righe:
        r["ok"] = abs(r["misurato"] / r["formula"] - 1) < 0.1
    return righe


def formula_contro_simulazione(ctx, durata_s: float) -> tuple[list, dict]:
    """Rete piccola finta, con beta > 0 e regioni diverse: spettro della formula e della simulazione completa."""
    an = carica.finta(6, 5, 1)
    righe, curve = [], {}
    for nodo in ctx.cfg["nodi"]:
        rete = esperimento.prepara_rete(ctx, nodo, ctx.cfg["modello"], spettro.FREQS, an)
        _, veri = finti.modello_vero(rete, nodo, ctx.cfg["seme"])
        rete.azzera()
        with torch.no_grad():
            Sx = rete.spettro_sensori(veri)
        formula = np.log(torch.diagonal(Sx, dim1=1, dim2=2).real.cpu().numpy())
        sim = simulazione.spettro_simulato(rete, veri, durata_s=durata_s, seed=ctx.cfg["seme"])
        r = float(np.corrcoef(formula.ravel(), sim.ravel())[0, 1])
        scarto = float(np.exp(np.sqrt(np.mean((formula - sim) ** 2))))
        righe.append(dict(nodo=nodo, correlazione=r, fattore=scarto, ok=r > 0.97 and scarto < 1.25))
        curve[nodo] = {"formula": np.exp(formula).mean(1), "simulazione": np.exp(sim).mean(1)}
    return righe, curve


def letture(ctx) -> dict:
    """Una regione sola, senza rete: che differenza fa leggere E, l'ingresso netto o l'ingresso smussato."""
    an = carica.Anatomia(np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1)), np.zeros((1, 3)), ["r"], ["c"])
    f = lambda v: torch.full((1,), v, dtype=torch.float64)
    curve = {}
    for nome, lettura, liscio in (("E", "E", 0.0), ("ingresso netto", "ingresso_netto", 0.0), ("ingresso smussato", "ingresso_netto", 10.0)):
        rete = Rete("wc", an.C, an.D, an.L, spettro.FREQS, lettura=lettura, smussamento_ms=liscio, device=ctx.device)
        fis = dict(G=torch.tensor(0.0, dtype=torch.float64), beta=torch.zeros((1, 1), dtype=torch.float64), spinta=f(2.5),
                   scala_tempo=f(0.4), rumore=f(1.0), costanti={k: f(v) for k, v in rete.nodo.COSTANTI.items()})
        with torch.no_grad():
            p = rete.spettro_sensori(fis)[:, 0, 0].real.cpu().numpy()
        curve[nome] = p / p.sum()
    return curve


def recupero(ctx) -> list:
    """Dati finti fatti dal modello: il fit ritrova spettro E sincronia? Se no, un fallimento sui dati veri non
    direbbe nulla sul modello."""
    c = ctx.cfg["controlli"]
    righe = []
    base = ctx.run.cartella("controlli", "grezzi")
    for nodo in ctx.cfg["nodi"]:
        rete = esperimento.prepara_rete(ctx, nodo, ctx.cfg["modello"], spettro.FREQS)
        par_vero, veri = finti.modello_vero(rete, nodo, ctx.cfg["seme"] + 2)
        sigla = impronta([c["soggetti"], c["epoche"]])            # dati diversi = fit diversi
        f = finti.genera(base / f"recupero_{nodo}_{sigla}.npz", rete, veri, c["soggetti"], c["epoche"], ctx.cfg["seme"])
        d = divisione.carica(f, base / f"divisione_{sigla}.json", ctx.cfg["seme"])
        d["tetto"] = esperimento.errore.tetti(d["meta_a"], d["meta_b"], d["freqs"])
        res = esperimento.esegui_variante(ctx, nodo, "recupero", ctx.cfg["modello"], unisci(ctx.cfg["fit"], c.get("fit")), d,
                                          cartella=base / f"{nodo}_{sigla}", fase="controlli")
        if not res:
            righe.append(dict(nodo=nodo, ok=False))
            continue
        m = res[0]["validazione"]
        with torch.no_grad():                               # fondo dei parametri veri = quello usato per i dati
            rete.azzera()
            Sx = rete.spettro_sensori(veri)
            par_vero.p["log_fondo"].fill_(float(np.log(0.02 * torch.diagonal(Sx, dim1=1, dim2=2).real.mean().item())))
        rete.azzera()
        vero = confronto.valuta(rete, par_vero, d["validazione"], d["freqs"], d["tetto"])[0]
        tetto = confronto.tetto_dati(d["meta_a"], d["meta_b"], d["freqs"])
        ok = confronto.realistico(m, tetto, ctx.cfg["soglie"])
        righe.append(dict(nodo=nodo, errore_fit=m["punteggio"], errore_dei_veri=vero["punteggio"], fattore_spettro=m["fattore_spettro"], tetto_spettro=tetto["fattore_spettro"],
                          mappa_alfa=m["mappa_alfa"], tetto_mappa=tetto["mappa_alfa"], forza=m["forza_sincronia"],
                          ok=ok["spettro"] and ok["sincronia"]))
    return righe


def esegui(ctx):
    c = ctx.cfg["controlli"]
    figure = ctx.run.cartella("controlli", "figure")
    rep = ["# Controlli del codice", ""]

    righe = parte_fasulla(ctx.cfg["seme"])
    fig.figura_parte_fasulla(figure / "parte_fasulla.png", righe)
    rep += ["## Parte fasulla della sincronia", "", confronto.tabella(righe, ["re", "epoche", "misurato", "formula", "ok"]), ""]

    righe, curve = formula_contro_simulazione(ctx, c["durata_simulazione_s"])
    fig.figura_spettri(figure / "formula_simulazione.png", spettro.FREQS, curve, "Formula e simulazione completa devono coincidere.")
    rep += ["## Formula contro simulazione", "", confronto.tabella(righe, ["nodo", "correlazione", "fattore", "ok"]), ""]

    if "wc" in ctx.cfg["nodi"]:
        fig.figura_spettri(figure / "letture_wc.png", spettro.FREQS, {"WC, una regione": letture(ctx)},
                           "Spettri normalizzati delle tre letture.")
        rep += ["## Letture di WC", "", "Vedi `figure/letture_wc.png`.", ""]

    if c.get("recupero", True):
        righe = recupero(ctx)
        rep += ["## Recupero su dati finti", "",
                "Il fit funziona se `errore_fit` e' vicino a `errore_dei_veri` (validazione). La mappa alfa sui dati finti "
                "e' poco affidabile: non giudicare da `ok` soltanto.", "",
                confronto.tabella(righe, ["nodo", "errore_fit", "errore_dei_veri", "fattore_spettro", "tetto_spettro", "mappa_alfa", "tetto_mappa",
                                   "forza", "ok"]), ""]

    (ctx.run.cartella("controlli", "report") / "controlli.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
