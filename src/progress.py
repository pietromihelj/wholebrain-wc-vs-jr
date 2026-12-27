"""Avanzamento in tempo reale: al massimo due righe che si aggiornano, piu' una riga fissa a ogni passo importante.

    riga "Totale": quanto dell'intera corsa e' fatto e quanto manca (stima dalla durata dei passi gia' finiti)
    riga "Ora":    il passo in corso e, nei fit, l'errore migliore trovato finora

La barra misura il LAVORO fatto, non la vicinanza al valore giusto: va solo avanti.
Finche' non si chiama `P.open(...)` tutto e' un no-op (test e uso da libreria non stampano nulla).
Su file o pipe (non un terminale) stampa una riga ogni 30 s. `status_path` (json) tiene le stesse informazioni su disco.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from tqdm import tqdm


def fmt_time(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d}"


class Progress:
    def __init__(self):
        self.on = False

    def open(self, label: str, units: float, status_path=None, two_lines: bool = True):
        """`units` = numero di passi (di solito fit) dell'intera corsa."""
        self.close()
        self.on, self.label, self.units = True, label, float(units)
        self.status_path = Path(status_path) if status_path else None
        self.tty = sys.stderr.isatty()
        self.t0 = time.time()
        self.done = self.time_done = self.units_timed = 0.0
        self.part_text, self.name, self.f, self.weight, self.err, self.t_fit = "", "", 0.0, 0.0, None, self.t0
        self.last_plain = self.last_status = 0.0
        self.bars = []
        if self.tty:
            for pos in range(2 if two_lines else 1):
                self.bars.append(tqdm(total=1000, position=pos, bar_format="{desc} {bar:16} {unit}", dynamic_ncols=True,
                                      leave=True, mininterval=0.2))
        self._draw(force=True)

    def part(self, text: str):
        if self.on:
            self.part_text = text
            self._draw(force=True)

    @contextmanager
    def fit(self, name: str, weight: float = 1.0, timed: bool = True):
        """Un passo dell'avanzamento. `timed=False`: la sua durata non entra nella stima del tempo (passi diversi dai fit)."""
        if not self.on:
            yield
            return
        self.name, self.f, self.weight, self.err, self.t_fit = name, 0.0, weight, None, time.time()
        self._draw(force=True)
        yield
        if timed:
            self.time_done += time.time() - self.t_fit
            self.units_timed += weight
        self.done += weight
        self.f = self.weight = 0.0
        self._draw(force=True)

    def frac(self, f: float, err: float | None = None):
        """Frazione (0-1) del passo in corso; non torna indietro. `err`: errore corrente (si mostra il migliore)."""
        if not self.on:
            return
        self.f = max(self.f, min(float(f), 1.0))
        if err is not None and err < 1e5:                     # sopra: penalita' di instabilita', non e' un errore vero
            self.err = err if self.err is None else min(self.err, err)
        self._draw()

    def note(self, text: str):
        """Riga fissa, resta sullo schermo."""
        if not self.on:
            return
        if self.tty:
            tqdm.write(text, file=sys.stderr)
        else:
            print(text, file=sys.stderr, flush=True)
        self._draw(force=True)

    def eta(self) -> float | None:
        remaining = self.units - self.done - self.f * self.weight
        if self.units_timed > 0:
            per_unit = self.time_done / self.units_timed
        elif self.done + self.f * self.weight > 0.3:
            per_unit = (time.time() - self.t0) / (self.done + self.f * self.weight)
        else:
            return None
        return max(remaining, 0.0) * per_unit

    def _draw(self, force: bool = False):
        total = min((self.done + self.f * self.weight) / self.units, 1.0) if self.units else 0.0
        eta = self.eta()
        left = "stimo il tempo..." if eta is None else f"restano ~{fmt_time(eta)}"
        head = " | ".join(x for x in (self.part_text, f"{100 * total:.0f}%", left, f"trascorso {fmt_time(time.time() - self.t0)}") if x)
        err = "" if self.err is None else f"errore {self.err:.3g}"
        if self.tty:
            self.bars[0].n = int(1000 * total)
            self.bars[0].set_description_str(f"Totale {self.label}", refresh=False)
            if len(self.bars) == 1:
                self.bars[0].unit = " | ".join(x for x in (head, self.name) if x)
            else:
                self.bars[0].unit = head
                self.bars[1].n = int(1000 * self.f)
                self.bars[1].set_description_str(f"Ora    {self.name}", refresh=False)
                self.bars[1].unit = err
            for b in self.bars:
                b.refresh()
        elif time.time() - self.last_plain >= 30:
            self.last_plain = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] {self.label} | {head} | {self.name} {err}", file=sys.stderr, flush=True)
        if self.status_path and (force or time.time() - self.last_status >= 2):
            self.last_status = time.time()
            self._save(total, eta)

    def _save(self, total: float, eta: float | None):
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(corsa=self.label, parte=self.part_text, passo=self.name, frazione_passo=round(self.f, 3),
                                       frazione_totale=round(total, 4), passi_finiti=self.done, passi_totali=self.units,
                                       errore=self.err, secondi_trascorsi=round(time.time() - self.t0),
                                       secondi_rimanenti=None if eta is None else round(eta),
                                       aggiornato=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def close(self):
        if not self.on:
            return
        for b in getattr(self, "bars", []):
            b.close()
        if self.status_path:
            self._save(min(self.done / self.units, 1.0) if self.units else 1.0, 0.0)
        self.on = False


P = Progress()
