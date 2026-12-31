"""Il mattone di tutto: una VARIANTE del modello = un imbuto di fit (una volta per ripetizione), poi la valutazione.

Modello completo, ablazioni, iperparametri e aggiunte sono tutte varianti. Ogni variante ha la sua cartella, con
nome + impronta delle sue scelte: cio' che e' gia' fatto non si rifa, e un fit interrotto riprende.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from ..anatomia import connettoma, ritardi
from ..dati import divisione
from ..fit import errore, imbuto, limiti as lim
from ..modello.parametri import LIVELLI, Parametri
from ..modello.rete import Rete, staccati
from ..utili import monitor
from ..utili.esecuzioni import impronta
from . import confronto, piano


def apri_dati(ctx, apri_test: bool = False) -> dict:
    f, div = ctx.file_dati()
    if not f.exists():
        raise SystemExit(f"manca il file dei dati {f}: eseguire prima la fase `dati`")
    ctx.run.controlla_dati(f)
    d = divisione.carica(f, div, ctx.cfg["seme"], apri_test)
    if len(d["canali"]) != ctx.anatomia.L.shape[0] or (not ctx.anatomia.finta and d["canali"] != list(ctx.anatomia.canali)):
        raise SystemExit("i canali dei dati non coincidono con quelli del leadfield")
    d["tetto"] = errore.tetti(d["meta_a"], d["meta_b"], d["freqs"])
    return d


def prepara_rete(ctx, nodo: str, mod: dict, freqs, anatomia=None) -> Rete:
    an = anatomia or ctx.anatomia
    c = mod["connettoma"]
    Cn = connettoma.prepara(an.C, an.D, c["scala"], c["struttura"], ctx.cfg["seme"])
    return Rete(nodo, Cn, ritardi.prepara(an.D, mod["ritardi"]), an.L, freqs, mod["velocita"], mod.get("finestra_s", 2.0),
                mod["lettura"][nodo], mod.get("smussamento_ms", {}).get(nodo, 0.0), ctx.device)


def livelli(mod: dict) -> dict:
    return {k: v for k, v in mod["parametri"].items() if k in LIVELLI}


def n_tipi(mod: dict) -> int:
    return int(mod["parametri"].get("n_tipi", 4))


def nuovi_parametri(ctx, rete, mod) -> Parametri:
    """Contenitore con la forma giusta; i valori si caricano dopo."""
    ini = dict(G=1.0, spinta=1.0, scala_tempo=1.0, beta=0.3, guadagno=1.0, fondo=1e-9)
    return Parametri(rete.nodo, rete.Cn.cpu().numpy(), livelli(mod), ini, n_tipi(mod), ctx.cfg["seme"], rete.device)


def bersaglio_di(cfg_fit: dict, dati: dict, gruppo: str, device: str):
    """Cio' che il fit deve riprodurre; i pesi di spettro e sincronia agiscono dividendo i tetti."""
    tetto = (dati["tetto"][0] / cfg_fit["peso_spettro"], dati["tetto"][1] / cfg_fit["peso_sincronia"])
    return errore.bersaglio(dati[gruppo], dati["freqs"], tetto, device)


def cartella_variante(ctx, nodo: str, nome: str, mod: dict, cfg_fit: dict, cartella=None) -> Path:
    sigla = impronta([nodo, mod, cfg_fit])
    base = cartella or ctx.run.cartella("fit", "grezzi") / nodo
    esistenti = sorted(p for p in base.glob(f"*_{sigla}") if p.is_dir())
    return esistenti[0] if esistenti else base / f"{nome}_{sigla}"


def una_ripetizione(ctx, lavoro: dict, dati: dict, anatomia=None, cartella=None) -> Path:
    """Un imbuto intero per la variante di `lavoro`; ritorna la sua cartella."""
    nodo, mod, cfg_fit, k = lavoro["nodo"], lavoro["mod"], lavoro["cfg_fit"], lavoro["rip"]
    dove = cartella_variante(ctx, nodo, lavoro["nome"], mod, cfg_fit, cartella)
    dove.mkdir(parents=True, exist_ok=True)
    finita = dove / f"finita_r{k}.json"
    if finita.exists():                                     # gia' fatta (anche con un altro nome): solo il monitor
        if not monitor.gia_finito(ctx.run.cartella_base, lavoro["id"]):
            monitor.Diario(ctx.run.cartella_base, lavoro, dove).fine(**json.loads(finita.read_text(encoding="utf-8")))
        return dove
    diario = monitor.Diario(ctx.run.cartella_base, lavoro, dove)
    (dove / "modello.json").write_text(json.dumps(dict(nodo=nodo, modello=mod, fit=cfg_fit), indent=1), encoding="utf-8")
    rete = prepara_rete(ctx, nodo, mod, dati["freqs"], anatomia)
    b = bersaglio_di(cfg_fit, dati, "train", rete.device)
    intervalli = lim.intervalli(ctx.cfg["limiti"], nodo)
    diario.nota("inizio (o ripresa) del fit")
    try:
        finali = imbuto.cerca(rete, b, livelli(mod), ctx.cfg["esplorazione"][nodo], intervalli, cfg_fit,
                              ctx.cfg["seme"] + 1000 * k, n_tipi(mod), dove / f"imbuto_r{k}.pt", diario)
        if not finali:
            warnings.warn(f"{nodo} {lavoro['nome']}: nessuna partenza stabile")
            diario.nota("nessuna partenza stabile")
            diario.fine("fallito")
            return dove
        for j, r in enumerate(finali):
            salva_soluzione(dove / f"partenza_{k * 100 + j:04d}.json", rete, r, dati, intervalli, k)
    except BaseException as e:
        diario.nota(f"interrotto: {type(e).__name__}: {e}"[:300])
        diario.fine("fallito")
        raise
    risultati = [r for r in leggi_variante(dove) if r["ripetizione"] == k]
    migliore = risultati[0]
    figura = None
    if lavoro["nome"] == "completo":
        from ..figure import fit as fig_fit
        figura = f"figure/{lavoro['id']}.png"                  # relativa alla cartella monitor
        (ctx.run.cartella_base / "monitor" / "figure").mkdir(parents=True, exist_ok=True)
        fig_fit.figura_fit(ctx.run.cartella_base / "monitor" / figura, dati["freqs"], dati["validazione"], migliore,
                           f"{nodo.upper()} modello completo")
    esito = dict(errore_validazione=migliore["validazione"]["punteggio"], migliore=migliore["errore_fit"], figura=figura)
    finita.write_text(json.dumps(esito), encoding="utf-8")
    diario.nota(f"finito: errore in validazione {esito['errore_validazione']:.3g}")
    diario.fine(**esito)
    return dove


def salva_soluzione(uscita: Path, rete, r: dict, dati: dict, intervalli: dict, ripetizione: int):
    """Una soluzione del fit: metriche (json) e vettori (npz)."""
    par, T = r["par"], r["temperatura"]
    train, vett = confronto.valuta(rete, par, dati["train"], dati["freqs"], dati["tetto"], T)
    val, vett_val = confronto.valuta(rete, par, dati["validazione"], dati["freqs"], dati["tetto"], T)
    fis = staccati(par.fisici(T))
    valori = {k: fis[k].cpu().numpy() for k in ("G", "beta", "spinta", "scala_tempo", "rumore")}
    valori.update({f"cost_{k}": v.cpu().numpy() for k, v in fis["costanti"].items()})
    np.savez(uscita.with_suffix(".npz"), storia=np.asarray(r.get("storia", [])), log_psd=vett["log_psd"],
             eccesso=vett["eccesso"], log_psd_val=vett_val["log_psd"], eccesso_val=vett_val["eccesso"], **valori,
             **{f"par_{k}": v for k, v in par.stato().items()})
    uscita.write_text(json.dumps(dict(train=train, validazione=val, ripetizione=ripetizione, errore_fit=r["errore"],
                      passi=r["passi"], temperatura=T, duro=par.duro, fuori_limiti=lim.fuori(fis, intervalli)),
                      indent=1), encoding="utf-8")


def esegui_variante(ctx, nodo: str, nome: str, mod: dict, cfg_fit: dict, dati: dict, anatomia=None,
                    cartella=None, fase: str = "fit") -> list[dict]:
    """Tutte le soluzioni di tutte le ripetizioni, dalla migliore (punteggio sul train) alla peggiore."""
    for k in range(piano.ripetizioni(ctx.cfg, nome)):
        lavoro = piano.lavoro(ctx.cfg, fase, nodo, nome, k, mod=mod, cfg_fit=cfg_fit)
        dove = una_ripetizione(ctx, lavoro, dati, anatomia, cartella)
    return leggi_variante(dove)


def leggi_variante(dove) -> list[dict]:
    out = []
    for f in sorted(Path(dove).glob("partenza_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        r.update(numero=int(f.stem.split("_")[1]), cartella=str(dove), vettori=str(f.with_suffix(".npz")))
        out.append(r)
    return sorted(out, key=lambda r: r["train"]["punteggio"])


def migliori_per_ripetizione(risultati: list) -> list[float]:
    """Errore in validazione della soluzione migliore (sul train) di ogni ripetizione."""
    per_rip = {}
    for r in risultati:                                     # gia' ordinati: il primo di ogni ripetizione e' il migliore
        per_rip.setdefault(r["ripetizione"], r["validazione"]["punteggio"])
    return list(per_rip.values())


def spread(risultati: list) -> tuple[float, bool]:
    """(quanto oscilla il risultato da solo, se la stima e' affidabile). Con piu' ripetizioni: deviazione del
    migliore di ciascuna. Con una sola: soluzioni finali dello stesso imbuto, che sono parenti e la sottostimano."""
    per_rip = migliori_per_ripetizione(risultati)
    if len(per_rip) > 1:
        return float(np.std(per_rip)), True
    top = [r["validazione"]["punteggio"] for r in risultati[: max(2, (len(risultati) + 1) // 2)]]
    return (float(np.std(top)) if len(top) > 1 else 0.0), False


def carica_parametri(ctx, rete, mod, risultato) -> Parametri:
    z = np.load(risultato["vettori"])
    par = nuovi_parametri(ctx, rete, mod)
    par.carica({k[4:]: z[k] for k in z.files if k.startswith("par_")}, risultato["duro"])
    return par
