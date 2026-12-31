"""Il mattone di tutto: una VARIANTE del modello = esplorazione, molte partenze, un fit per partenza, valutazione.

Modello completo, ablazioni, iperparametri e aggiunte sono tutte varianti. Ogni variante ha la sua cartella, con
nome + impronta delle sue scelte: cio' che e' gia' fatto non si rifa.
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from ..anatomia import connettoma, ritardi
from ..dati import divisione
from ..fit import errore, evolutiva, imbuto, limiti as lim, ottimizzatore, partenze
from ..modello.parametri import LIVELLI, Parametri
from ..modello.rete import Rete, staccati
from ..utili.esecuzioni import impronta
from ..utili.progresso import P
from . import confronto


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


def nuovi_parametri(ctx, rete, mod, partenza: dict, seme: int) -> Parametri:
    par = Parametri(rete.nodo, rete.Cn.cpu().numpy(), livelli(mod), partenza, mod["parametri"].get("n_tipi", 4), seme, rete.device)
    if partenza.get("scarto", 0) > 0:                      # partenze oltre la prima di ogni fascia: regioni diverse a caso
        import torch
        rng = np.random.default_rng(seme)
        with torch.no_grad():
            for k, x in par.p.items():
                if k.startswith("sc_"):
                    x += torch.as_tensor(rng.normal(0, partenza["scarto"], x.shape), device=rete.device)
    return par


def esegui_variante(ctx, nodo: str, nome: str, mod: dict, cfg_fit: dict, dati: dict, anatomia=None,
                    cartella=None) -> list[dict]:
    """Risultati di tutte le partenze riuscite, dal migliore (punteggio sul train) al peggiore."""
    sigla = impronta([nodo, mod, cfg_fit])
    base = cartella or ctx.run.cartella("fit", "grezzi") / nodo
    esistenti = sorted(base.glob(f"*_{sigla}"))
    dove = esistenti[0] if esistenti else base / f"{nome}_{sigla}"
    dove.mkdir(parents=True, exist_ok=True)
    (dove / "modello.json").write_text(json.dumps(dict(nome=nome, nodo=nodo, modello=mod, fit=cfg_fit), indent=1), encoding="utf-8")
    freqs, tetto = dati["freqs"], dati["tetto"]
    rete = prepara_rete(ctx, nodo, mod, freqs, anatomia)
    b = errore.bersaglio(dati["train"], freqs, tetto, rete.device)
    intervalli = lim.intervalli(ctx.cfg["limiti"], nodo)

    if cfg_fit.get("metodo", "adam") == "lm":
        _esegui_lm(ctx, nodo, nome, mod, cfg_fit, dati, rete, b, intervalli, dove)
        return leggi_variante(dove)

    elenco = dove / "partenze.json"
    if elenco.exists():
        inizi = json.loads(elenco.read_text(encoding="utf-8"))
    else:
        P.open(f"{nodo} {nome}: esplorazione", 1, two_lines=False)
        with P.fit("esplorazione", timed=False):
            pesi_err = (cfg_fit["peso_spettro"], cfg_fit["peso_sincronia"])
            ricerca = cfg_fit.get("ricerca", "sobol")
            if ricerca == "evolutiva":
                inizi = evolutiva.cerca(rete, b, livelli(mod), ctx.cfg["esplorazione"][nodo], intervalli, cfg_fit["evolutiva"],
                                        int(cfg_fit["partenze"]), pesi_err, cfg_fit["peso_limiti"], ctx.cfg["seme"], P.frac)
            elif ricerca == "sobol":
                inizi = partenze.esplora(rete, b, livelli(mod), ctx.cfg["esplorazione"][nodo],
                                         int(cfg_fit["punti_esplorazione"]), int(cfg_fit["partenze"]), pesi_err,
                                         ctx.cfg["seme"], P.frac)
            else:
                raise ValueError(f"fit.ricerca sconosciuta: {ricerca} (sobol | evolutiva)")
        P.close()
        if not inizi:
            warnings.warn(f"{nodo} {nome}: nessuna partenza stabile")
            return []
        giro = len(inizi)
        k = 0
        while len(inizi) < int(cfg_fit["partenze"]):       # le fasce sono finite: si ripetono con regioni diverse
            inizi.append(dict(inizi[k % giro], scarto=0.05 * (1 + k // giro)))
            k += 1
        elenco.write_text(json.dumps(inizi, indent=1), encoding="utf-8")

    P.open(f"{nodo} {nome}", len(inizi), dove / "progresso.json")
    for j, partenza in enumerate(inizi):
        uscita = dove / f"partenza_{j:03d}.json"
        with P.fit(f"partenza {j + 1}/{len(inizi)}"):
            if uscita.exists():
                continue
            try:
                par = nuovi_parametri(ctx, rete, mod, partenza, ctx.cfg["seme"] + j)
                res = ottimizzatore.fit(rete, par, b, cfg_fit, intervalli, P.frac)
                train, vett = confronto.valuta(rete, par, dati["train"], freqs, tetto, res["temperatura"])
                val, vett_val = confronto.valuta(rete, par, dati["validazione"], freqs, tetto, res["temperatura"])
                fis = staccati(par.fisici(res["temperatura"]))
            except RuntimeError as e:
                warnings.warn(f"{nodo} {nome} partenza {j}: {e}")
                uscita.write_text(json.dumps(dict(errore=str(e))), encoding="utf-8")
                continue
            _salva(uscita, rete, par, dati, res, partenza, intervalli, train, vett, val, vett_val, fis)
    P.close()
    return leggi_variante(dove)


def _salva(uscita, rete, par, dati, res, partenza, intervalli, train, vett, val, vett_val, fis):
    valori = {k: fis[k].cpu().numpy() for k in ("G", "beta", "spinta", "scala_tempo", "rumore")}
    valori.update({f"cost_{k}": v.cpu().numpy() for k, v in fis["costanti"].items()})
    np.savez(uscita.with_suffix(".npz"), storia=res["storia"], log_psd=vett["log_psd"], eccesso=vett["eccesso"],
             log_psd_val=vett_val["log_psd"], eccesso_val=vett_val["eccesso"], **valori,
             **{f"par_{k}": v for k, v in par.stato().items()})
    uscita.write_text(json.dumps(dict(train=train, validazione=val, partenza=partenza, ritorni=res["ritorni"],
                      passi=res["passi_fatti"], motivi=res["motivi"], temperatura=res["temperatura"], duro=par.duro,
                      tipi=res["tipi"], fuori_limiti=lim.fuori(fis, intervalli)), indent=1), encoding="utf-8")


def _esegui_lm(ctx, nodo, nome, mod, cfg_fit, dati, rete, b, intervalli, dove):
    """Imbuto di partenze con Levenberg-Marquardt: fa da esplorazione e da fit insieme."""
    if (dove / "partenza_000.json").exists():
        return
    P.open(f"{nodo} {nome}: imbuto LM", 1, two_lines=False)
    with P.fit("imbuto", timed=False):
        finali = imbuto.cerca(rete, b, livelli(mod), ctx.cfg["esplorazione"][nodo], intervalli, cfg_fit, ctx.cfg["seme"], P.frac)
    P.close()
    for j, r in enumerate(finali):
        par = r["par"]
        train, vett = confronto.valuta(rete, par, dati["train"], dati["freqs"], dati["tetto"])
        val, vett_val = confronto.valuta(rete, par, dati["validazione"], dati["freqs"], dati["tetto"])
        res = dict(storia=np.array([[r["errore"], train["punteggio"], 0.0]]), ritorni=0, passi_fatti=r["passi"], motivi={},
                   temperatura=1.0, tipi={})
        _salva(dove / f"partenza_{j:03d}.json", rete, par, dati, res, dict(G=1.0, spinta=1.0, scala_tempo=1.0, beta=0.3, guadagno=1.0, fondo=1e-9, errore=r["errore"]), intervalli, train, vett, val,
               vett_val, staccati(par.fisici()))


def leggi_variante(dove) -> list[dict]:
    out = []
    for f in sorted(dove.glob("partenza_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "errore" not in r:
            r.update(numero=int(f.stem.split("_")[1]), cartella=str(dove), vettori=str(f.with_suffix(".npz")))
            out.append(r)
    return sorted(out, key=lambda r: r["train"]["punteggio"])


def spread(risultati: list) -> float:
    """Quanto variano i fit: deviazione del punteggio di validazione nella meta' migliore delle partenze."""
    top = [r["validazione"]["punteggio"] for r in risultati[: max(2, (len(risultati) + 1) // 2)]]
    return float(np.std(top)) if len(top) > 1 else 0.0


def carica_parametri(ctx, rete, mod, risultato) -> Parametri:
    z = np.load(risultato["vettori"])
    par = nuovi_parametri(ctx, rete, mod, dict(risultato["partenza"], scarto=0), ctx.cfg["seme"])
    par.carica({k[4:]: z[k] for k in z.files if k.startswith("par_")}, risultato["duro"])
    return par
