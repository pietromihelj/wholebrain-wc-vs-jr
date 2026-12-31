"""Risultati versionati: una cartella per "scelte + versione".

- stesse scelte e stessa versione: si riprende da dove si era;
- scelta diversa o `versione` aumentata a mano: cartella nuova;
- stesse scelte e versione ma codice o dati cambiati: ci si ferma e si chiede di aumentare la versione.
Le fasi, le ablazioni, gli iperparametri da provare e lo studio attorno NON cambiano la cartella (il modello
completo gia' fittato si riusa).
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

RADICE = Path(__file__).resolve().parents[2]
CHIAVI_SCELTE = ("dati", "anatomia", "modello", "fit", "seme", "limiti", "esplorazione")
CHIAVI_DELLA_MACCHINA = ("lemon_radice", "processi", "file")


def impronta(oggetto, lunghezza: int = 8) -> str:
    testo = json.dumps(oggetto, sort_keys=True, default=str)
    return hashlib.sha1(testo.encode()).hexdigest()[:lunghezza]


def impronta_codice() -> str:
    h = hashlib.sha1()
    for p in sorted([*(RADICE / "src").rglob("*.py"), *(RADICE / "scripts").glob("*.py"), RADICE / "esegui.py"]):
        h.update(p.relative_to(RADICE).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def impronta_file(percorso) -> str:
    h = hashlib.sha1()
    with open(percorso, "rb") as f:
        for pezzo in iter(lambda: f.read(1 << 22), b""):
            h.update(pezzo)
    return h.hexdigest()[:10]


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RADICE, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def _piatto(d, prefisso=""):
    if not isinstance(d, dict):
        return {prefisso: d}
    out = {}
    for k, v in d.items():
        out.update(_piatto(v, f"{prefisso}.{k}" if prefisso else str(k)))
    return out


class Esecuzione:
    def __init__(self, cfg: dict, radice_risultati):
        self.cfg = cfg
        self.radice = Path(radice_risultati)
        scelte = {k: cfg.get(k) for k in CHIAVI_SCELTE}
        scelte["dati"] = {k: v for k, v in (cfg.get("dati") or {}).items() if k not in CHIAVI_DELLA_MACCHINA}
        self.scelte = scelte
        self.nome, self.versione = cfg["nome"], int(cfg["versione"])
        self.sigla = impronta(scelte)
        self.cartella_base = self.radice / "esecuzioni" / f"{self.nome}_{self.sigla}_v{self.versione}"
        self.info_file = self.cartella_base / "info.json"
        self._apri()

    def _apri(self):
        codice = impronta_codice()
        if self.info_file.exists():
            info = json.loads(self.info_file.read_text(encoding="utf-8"))
            if info["codice"] != codice:
                raise SystemExit(f"Il codice e' cambiato dall'inizio di {self.cartella_base.name}: aumentare `versione` "
                                 "nella configurazione per non mescolare risultati di codici diversi.")
            return
        self.cartella_base.mkdir(parents=True, exist_ok=True)
        (self.cartella_base / "config.json").write_text(json.dumps(self.cfg, indent=1, default=str), encoding="utf-8")
        info = dict(codice=codice, commit=_git(), seme=self.cfg["seme"], creata=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.info_file.write_text(json.dumps(info, indent=1), encoding="utf-8")
        self.registra("creata", "", "")

    def controlla_dati(self, percorso):
        """Ricorda quali dati usa questa esecuzione e si ferma se cambiano."""
        info = json.loads(self.info_file.read_text(encoding="utf-8"))
        h = impronta_file(percorso)
        if "dati" not in info:
            info["dati"] = h
            self.info_file.write_text(json.dumps(info, indent=1), encoding="utf-8")
        elif info["dati"] != h:
            raise SystemExit(f"I dati in {percorso} non sono quelli di {self.cartella_base.name}: aumentare `versione`.")

    def cartella(self, fase: str, tipo: str | None = None) -> Path:
        p = self.cartella_base / fase / tipo if tipo else self.cartella_base / fase
        p.mkdir(parents=True, exist_ok=True)
        return p

    def registra(self, fase: str, nodo: str, risultato: str):
        """Una riga in registro.csv: cosa e' cambiato rispetto alla precedente esecuzione con lo stesso nome."""
        registro = self.radice / "registro.csv"
        cambiato = ""
        precedenti = sorted((p for p in (self.radice / "esecuzioni").glob(f"{self.nome}_*/config.json")
                             if p.parent != self.cartella_base), key=lambda p: p.stat().st_mtime)
        if fase == "creata" and precedenti:
            vecchio = _piatto(json.loads(precedenti[-1].read_text(encoding="utf-8")))
            nuovo = _piatto(json.loads(json.dumps(self.cfg, default=str)))
            cambiato = "; ".join(f"{k}: {vecchio.get(k)} -> {nuovo.get(k)}" for k in sorted(set(vecchio) | set(nuovo))
                                 if vecchio.get(k) != nuovo.get(k) and k.split(".")[0] in (*CHIAVI_SCELTE, "versione"))
        nuovo_file = not registro.exists()
        registro.parent.mkdir(parents=True, exist_ok=True)
        with registro.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nuovo_file:
                w.writerow(["quando", "esecuzione", "fase", "nodo", "cambiato", "risultato"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), self.cartella_base.name, fase, nodo, cambiato, risultato])
