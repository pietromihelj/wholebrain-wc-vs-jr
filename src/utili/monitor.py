"""Seguire gli esperimenti: una pagina globale, una per esperimento, e una tabella da terminale (`monitor.py`).

Ogni esperimento scrive il suo stato in <esecuzione>/monitor/stati/<id>.json. Le pagine si ricostruiscono da quei
file: funzionano anche con piu' fit in parallelo e si aprono in un browser senza alcun server.
    results/monitor.html                        porta sempre all'ultima esecuzione
    <esecuzione>/monitor/index.html             tutti gli esperimenti
    <esecuzione>/monitor/esperimento_<id>.html  un esperimento
"""
from __future__ import annotations

import html
import json
import math
import os
import time
from pathlib import Path

FERMO_S = 600            # nessuna scrittura da tanto = probabilmente il processo e' morto
OGNI_S = 15              # ogni quanto si ridisegnano le pagine
STATI = dict(in_coda=("○", "in coda"), in_corso=("●", "in corso"), finito=("✓", "finito"),
             fallito=("✕", "fallito"), fermo=("⚠", "fermo?"))
LEGENDA = ("Errore = quanto il modello sbaglia, in unità di «quanto un gruppo di persone sbaglia a prevederne un altro». "
           "Più basso è meglio; sotto 2 è al livello dei dati.")
TAPPE = ("partenze a caso", "le migliori continuano", "poche fino in fondo", "salti", "ultima rifinitura",
         "scelta dei tipi")


def _leggi(f: Path, altrimenti=None):
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return altrimenti


def _scrivi(f: Path, testo: str):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(testo, encoding="utf-8")
    try:
        os.replace(tmp, f)
    except OSError:                       # file aperto da un altro programma: si riprova al giro dopo
        tmp.unlink(missing_ok=True)


def durata(s) -> str:
    if s is None:
        return "?"
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"


def numero(x) -> str:
    return "–" if x is None or not math.isfinite(x) else f"{x:.3g}"


class Diario:
    """Lo stato di un esperimento. `scrivi` si puo' chiamare spesso: scrive su disco al massimo ogni 5 secondi."""

    def __init__(self, radice: Path, lavoro: dict, cartella: Path | None = None):
        self.radice = Path(radice)
        self.file = self.radice / "monitor" / "stati" / f"{lavoro['id']}.json"
        prima = _leggi(self.file, {})
        self.base = prima.get("trascorso_s", 0.0) if prima.get("stato") != "finito" else 0.0
        self.t0 = time.time()
        self.ultimo = 0.0
        self.s = dict({k: lavoro[k] for k in ("id", "fase", "nodo", "nome", "rip", "scopo")},
                      stato="in_corso", note=prima.get("note", [])[-30:], cartella=str(cartella) if cartella else None)

    def nota(self, testo: str):
        self.s["note"] = (self.s["note"] + [f"{time.strftime('%d/%m %H:%M')}  {testo}"])[-40:]
        print(f"[{time.strftime('%H:%M:%S')}] {self.s['id']}: {testo}", flush=True)
        self.scrivi(True)

    def scrivi(self, forza: bool = False, **campi):
        self.s.update(campi)
        if not forza and time.time() - self.ultimo < 5:
            return
        self.ultimo = time.time()
        self.s.update(aggiornato=time.time(), trascorso_s=self.base + time.time() - self.t0)
        _scrivi(self.file, json.dumps(self.s))
        pagine(self.radice)

    def fine(self, stato: str = "finito", **campi):
        campi.setdefault("frazione", 1.0 if stato == "finito" else self.s.get("frazione", 0.0))
        self.scrivi(True, stato=stato, resta_s=0, **campi)
        pagine(self.radice, forza=True)


def gia_finito(radice: Path, identita: str) -> bool:
    return (_leggi(Path(radice) / "monitor" / "stati" / f"{identita}.json", {}) or {}).get("stato") == "finito"


def dichiara(radice: Path, lavori: list[dict]):
    """Annota gli esperimenti previsti, cosi' compaiono «in coda» prima di cominciare."""
    f = Path(radice) / "monitor" / "piano.json"
    piano = {x["id"]: x for x in _leggi(f, [])}
    for x in lavori:
        piano[x["id"]] = {k: x[k] for k in ("id", "fase", "nodo", "nome", "rip", "scopo")}
    _scrivi(f, json.dumps(list(piano.values()), indent=1))
    pagine(radice, forza=True)


def raccogli(radice: Path) -> list[dict]:
    radice = Path(radice)
    out, visti = [], set()
    for p in _leggi(radice / "monitor" / "piano.json", []):
        out.append(_leggi(radice / "monitor" / "stati" / f"{p['id']}.json") or dict(p, stato="in_coda", frazione=0.0))
        visti.add(p["id"])
    for f in sorted((radice / "monitor" / "stati").glob("*.json")):
        s = None if f.stem in visti else _leggi(f)
        if s:
            out.append(s)
    for s in out:
        if s["stato"] == "in_corso" and time.time() - s.get("aggiornato", 0) > FERMO_S:
            s["stato"] = "fermo"
    return out


def esiti(stati: list[dict]) -> dict:
    """{(nodo, nome): testo} per gli esperimenti finiti: un'ablazione serve oppure no?"""
    valori = {}
    for s in stati:
        if s["stato"] == "finito" and s["fase"] in ("fit", "ablazioni") and s.get("errore_validazione") is not None:
            valori.setdefault((s["nodo"], s["nome"]), []).append(s["errore_validazione"])
    out = {}
    for (nodo, nome), v in valori.items():
        if nome == "completo" or (nodo, "completo") not in valori:
            continue
        base = valori[(nodo, "completo")]
        d = sum(v) / len(v) - sum(base) / len(base)
        sd = [(sum((x - sum(g) / len(g)) ** 2 for x in g) / len(g)) ** 0.5 for g in (v, base) if len(g) > 1]
        if not sd:
            testo = f"{'peggiora' if d > 0 else 'migliora'} di {abs(d):.2g}"
        elif d > max(sd):
            testo = f"SERVE: senza, peggiora di {d:.2g}"
        elif d < -max(sd):
            testo = f"meglio senza: migliora di {-d:.2g}"
        else:
            testo = f"nessuna differenza visibile ({d:+.2g})"
        out[(nodo, nome)] = testo + (" (da confermare)" if min(len(v), len(base)) < 2 else "")
    return out


def totale(stati: list[dict], in_parallelo: int = 1) -> tuple[float, float | None]:
    """(frazione fatta, secondi che restano). La stima usa la durata degli esperimenti della stessa fase."""
    fatto = sum(1.0 if s["stato"] in ("finito", "fallito") else s.get("frazione", 0.0) for s in stati)
    durate = {}
    for s in stati:
        if s["stato"] == "finito" and s.get("trascorso_s", 0) > 1:
            durate.setdefault(s["fase"], []).append(s["trascorso_s"])
        elif s["stato"] == "in_corso" and s.get("resta_s") is not None:
            durate.setdefault(s["fase"], []).append(s.get("trascorso_s", 0) + s["resta_s"])
    medie = {k: sum(v) / len(v) for k, v in durate.items()}
    tutte = sum(medie.values()) / len(medie) if medie else None
    resta = 0.0
    for s in stati:
        if s["stato"] in ("finito", "fallito"):
            continue
        if s["stato"] == "in_corso" and s.get("resta_s") is not None:
            resta += s["resta_s"]
        elif medie.get(s["fase"], tutte) is None:
            resta = None
            break
        else:
            resta += medie.get(s["fase"], tutte)
    return (fatto / len(stati) if stati else 0.0), (None if resta is None else resta / max(in_parallelo, 1))


def _parallelo(radice: Path) -> int:
    return int((_leggi(Path(radice) / "monitor" / "macchina.json", {}) or {}).get("in_parallelo", 1))


# ---------------------------------------------------------------- disegni
CSS = """
:root{--bg:#f7f7f5;--card:#fff;--fg:#1c1c1a;--sub:#66665f;--line:#e2e2dc;--acc:#2f6fb0;--ok:#2e7d4f;--warn:#b86b00;--bad:#b3362b}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#20201e;--fg:#eeeeea;--sub:#a2a29a;--line:#34342f;--acc:#6aa9e8;--ok:#63bd85;--warn:#e3a14a;--bad:#e8776b}}
body{font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:0 auto;max-width:1000px;padding:20px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:26px 0 8px}a{color:inherit;text-decoration:none}
.sub{color:var(--sub)}.card{display:block;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:8px 0}
.riga{display:flex;gap:12px;justify-content:space-between;flex-wrap:wrap;align-items:baseline}
.barra{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:8px 0 4px}.barra i{display:block;height:100%;background:var(--acc)}
.in_corso{color:var(--acc)}.finito{color:var(--ok)}.fallito{color:var(--bad)}.fermo{color:var(--warn)}.in_coda{color:var(--sub)}
.grande{font-size:28px;font-weight:600}.tappe{display:flex;gap:4px;margin:8px 0}.tappe span{flex:1;border-top:5px solid var(--line);font-size:12px;color:var(--sub);padding-top:4px}
.tappe span.fatta{border-color:var(--ok)}.tappe span.ora{border-color:var(--acc);color:var(--fg);font-weight:600}
svg{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}text{fill:var(--sub);font-size:11px}
pre{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;white-space:pre-wrap;font-size:12px}
img{max-width:100%}
"""


def _pagina(titolo: str, corpo: str) -> str:
    return (f"<!doctype html><html lang='it'><head><meta charset='utf-8'><meta http-equiv='refresh' content='20'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(titolo)}</title>"
            f"<style>{CSS}</style></head><body>{corpo}<p class='sub'>Pagina scritta alle {time.strftime('%H:%M:%S del %d/%m')}, "
            f"si ricarica da sola ogni 20 secondi.</p></body></html>")


def _barra(f: float) -> str:
    return f"<div class='barra'><i style='width:{100 * f:.0f}%'></i></div>"


def _stato(s: dict) -> str:
    segno, parola = STATI[s["stato"]]
    if s["stato"] == "fermo":
        parola = f"fermo? nessun segno da {durata(time.time() - s.get('aggiornato', 0))}"
    return f"<span class='{s['stato']}'>{segno} {parola}</span>"


def _titolo(s: dict) -> str:
    return html.escape(s["nome"].replace("_", " ")) + (f" · ripetizione {s['rip'] + 1}" if s["rip"] else "")


def _scala_log(valori, lo, hi, a, b):
    l0, l1 = math.log10(lo), math.log10(hi)
    return [a + (math.log10(min(max(v, lo), hi)) - l0) / (l1 - l0 or 1) * (b - a) for v in valori]


def _curva(storia: list) -> str:
    v = [x for x in storia if x and x > 0]
    if len(v) < 2:
        return "<p class='sub'>La curva compare dopo le prime ottimizzazioni.</p>"
    lo, hi = min(min(v), 1.0), max(v)
    y = _scala_log(v, lo, hi, 190, 15)
    punti = " ".join(f"{45 + 540 * i / (len(v) - 1):.1f},{q:.1f}" for i, q in enumerate(y))
    righe = ""
    for t in (1, 2, 10, 100, 1000):
        if lo <= t <= hi:
            q = _scala_log([t], lo, hi, 190, 15)[0]
            tratto = " stroke-dasharray='5 4' style='stroke:var(--ok)'" if t == 2 else " style='stroke:var(--line)'"
            righe += f"<line x1='45' x2='585' y1='{q:.1f}' y2='{q:.1f}'{tratto}/><text x='6' y='{q + 4:.1f}'>{t}</text>"
    return (f"<h2>Come scende l'errore</h2><svg viewBox='0 0 600 215'>{righe}<polyline points='{punti}' fill='none' "
            f"style='stroke:var(--acc)' stroke-width='2'/><text x='45' y='208'>errore migliore dopo ogni ottimizzazione "
            f"(linea tratteggiata: livello dei dati)</text></svg>")


def _nuvola(errori: list) -> str:
    v = [x for x in errori if x and x > 0]
    if not v:
        return ""
    lo, hi = min(min(v), 1.0), max(max(v), 10.0)
    x = _scala_log(v, lo, hi, 20, 580)
    punti = "".join(f"<circle cx='{p:.1f}' cy='{18 + (i * 7) % 29}' r='3' style='fill:var(--acc);opacity:.55'/>"
                    for i, p in enumerate(x))
    tacche = "".join(f"<text x='{_scala_log([t], lo, hi, 20, 580)[0] - 5:.1f}' y='64'>{t}</text>"
                     for t in (1, 2, 10, 100, 1000) if lo <= t <= hi)
    return (f"<h2>Dove arrivano le partenze a caso</h2><svg viewBox='0 0 600 72'>{punti}{tacche}</svg>"
            "<p class='sub'>Un punto per partenza. Tanti punti a sinistra = il fit trova facilmente una buona valle.</p>")


def _dettaglio(s: dict, esito: str, radice: Path) -> str:
    c = [f"<p><a href='index.html'>← tutti gli esperimenti</a></p><h1>{s['nodo'].upper()} · {_titolo(s)}</h1>",
         f"<p>{html.escape(s['scopo'])}</p>",
         f"<div class='card'><div class='riga'><div>{_stato(s)}<br><span class='grande'>{numero(s.get('migliore'))}</span> "
         f"<span class='sub'>errore di fit migliore finora</span></div><div class='sub'>trascorso {durata(s.get('trascorso_s'))}"
         f"<br>restano al più {durata(s.get('resta_s'))}</div></div>{_barra(s.get('frazione', 0.0))}"]
    if s.get("errore_validazione") is not None:
        c.append(f"<p>Errore in <b>validazione</b> (persone non usate dal fit): <b>{numero(s['errore_validazione'])}</b>. "
                 f"{html.escape(esito)}</p>")
    c.append("</div>")
    if s.get("tappe"):
        classi = ["fatta" if i + 1 < s["tappa"] or s["stato"] == "finito" else "ora" if i + 1 == s["tappa"] else ""
                  for i in range(s["tappe"])]
        c.append("<div class='tappe'>" + "".join(f"<span class='{k}'>{i + 1}. {TAPPE[i]}</span>" for i, k in enumerate(classi))
                 + "</div>")
    if s["stato"] == "in_corso" and s.get("di_tappa"):
        riga = f"Ora: {s.get('nome_tappa', '')}, {s.get('in_tappa', 0) + 1} di {s.get('di_tappa', 1)}"
        if s.get("passo"):
            riga += f" · passo {s['passo']} di {s.get('di_passi')} · errore {numero(s.get('errore_ora'))}"
        c.append(f"<p class='sub'>{html.escape(riga)}</p>")
    c.append(_curva(s.get("storia", [])))
    c.append(_nuvola(s.get("errori_partenze", [])))
    if s.get("figura") and (radice / "monitor" / s["figura"]).exists():
        c.append(f"<h2>Spettro e sincronia: modello contro dati</h2><img src='{html.escape(s['figura'])}'>")
    c.append("<h2>Diario</h2><pre>" + html.escape("\n".join(reversed(s.get("note", []))) or "nessuna nota") + "</pre>")
    if s.get("cartella"):
        c.append(f"<p class='sub'>File: {html.escape(s['cartella'])}</p>")
    return _pagina(f"{s['nodo']} {s['nome']}", "".join(c))


_ultime: dict = {}


def pagine(radice: Path, forza: bool = False):
    radice = Path(radice)
    if not forza and time.time() - _ultime.get(radice, 0.0) < OGNI_S:
        return
    _ultime[radice] = time.time()
    stati = raccogli(radice)
    E = esiti(stati)
    frazione, resta = totale(stati, _parallelo(radice))
    conta = {k: sum(s["stato"] == k for s in stati) for k in STATI}
    c = [f"<h1>Esperimenti: {html.escape(radice.name)}</h1>",
         f"<div class='card'><div class='riga'><div><span class='grande'>{100 * frazione:.0f}%</span> "
         f"<span class='sub'>del totale</span></div><div class='sub'>restano circa {durata(resta)}</div></div>{_barra(frazione)}"
         "<div>" + " · ".join(f"<span class='{k}'>{STATI[k][0]} {n} {STATI[k][1]}</span>" for k, n in conta.items() if n)
         + f"</div></div><p class='sub'>{LEGENDA}</p>"]
    for nodo in sorted({s["nodo"] for s in stati}):
        c.append(f"<h2>{'Wilson–Cowan' if nodo == 'wc' else 'Jansen–Rit'}</h2>")
        for s in [x for x in stati if x["nodo"] == nodo]:
            esito = E.get((nodo, s["nome"]), "")
            destra = ""
            if s["stato"] == "finito" and s.get("errore_validazione") is not None:
                destra = f"validazione <b>{numero(s['errore_validazione'])}</b><br>{html.escape(esito)}"
            elif s["stato"] in ("in_corso", "fermo"):
                destra = f"errore <b>{numero(s.get('migliore'))}</b><br>"
                if s.get("tappe"):
                    destra += f"tappa {s.get('tappa')} di {s.get('tappe')} · "
                destra += f"restano {durata(s.get('resta_s'))}"
            c.append(f"<a class='card' href='esperimento_{s['id']}.html'><div class='riga'><div><b>{_titolo(s)}</b> {_stato(s)}"
                     f"<br><span class='sub'>{html.escape(s['scopo'])}</span></div><div style='text-align:right'>{destra}</div>"
                     "</div>" + (_barra(s.get("frazione", 0.0)) if s["stato"] in ("in_corso", "fermo") else "") + "</a>")
            _scrivi(radice / "monitor" / f"esperimento_{s['id']}.html", _dettaglio(s, esito, radice))
    _scrivi(radice / "monitor" / "index.html", _pagina("Esperimenti", "".join(c)))
    porta = radice.parent.parent / "monitor.html"              # results/monitor.html
    dove = (radice / "monitor" / "index.html").relative_to(porta.parent).as_posix()
    _scrivi(porta, f"<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='0; url={dove}'>"
                   f"<a href='{dove}'>Apri il monitor</a>")


def testo(radice: Path) -> str:
    """La stessa situazione per il terminale."""
    stati = raccogli(radice)
    E = esiti(stati)
    frazione, resta = totale(stati, _parallelo(radice))
    righe = [f"{Path(radice).name}: {100 * frazione:.0f}% fatto, restano circa {durata(resta)}", LEGENDA, ""]
    for s in stati:
        segno, parola = STATI[s["stato"]]
        riga = f"{segno} {s['nodo']:3} {s['nome'][:24]:24} r{s['rip'] + 1} {parola:8} {100 * s.get('frazione', 0.0):3.0f}%"
        if s["stato"] == "finito":
            riga += f"  validazione {numero(s.get('errore_validazione')):>6}  {E.get((s['nodo'], s['nome']), '')}"
        elif s["stato"] in ("in_corso", "fermo"):
            riga += (f"  errore {numero(s.get('migliore')):>6}  tappa {s.get('tappa', '-')}  restano {durata(s.get('resta_s'))}"
                     f"  | {s['scopo']}")
        righe.append(riga)
    return "\n".join(righe)
