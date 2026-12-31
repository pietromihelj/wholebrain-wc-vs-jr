"""La rete: nodi (WC o JR) collegati dal connettoma con ritardi. Spettro agli elettrodi con la formula lineare.

`fisici` e' il dizionario dei valori fisici (tensori) prodotto da `parametri.Parametri.fisici`:
    G (scalare), beta (n, n), spinta (n,), scala_tempo (n,), rumore (n,), costanti: {nome: (n,)}
Il modello e' differenziabile: il gradiente dell'errore rispetto a tutti i parametri si calcola in un colpo.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from ..misure import sincronia, spettro
from . import algebra, nodo_jr, nodo_wc, osservazione, stabilita

NODI = {"wc": nodo_wc, "jr": nodo_jr}


class Rete:
    def __init__(self, nodo: str, Cn, D, L, freqs=spettro.FREQS, velocita: float = 5.0, finestra_s: float = 2.0,
                 lettura: str | None = None, smussamento_ms: float = 0.0, device: str = "cpu", df: float = 0.25):
        self.nodo = NODI[nodo]
        self.lettura = lettura or self.nodo.LETTURE[0]
        if self.lettura not in self.nodo.LETTURE:
            raise ValueError(f"lettura {self.lettura!r} non valida per {nodo}: {self.nodo.LETTURE}")
        self.smussamento_s = smussamento_ms * 1e-3
        self.device = device
        t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=device)
        self.Cn, self.L = t(Cn), t(L).to(torch.complex128)
        self.tau = t(D) * 1e-3 / velocita                       # ritardi in secondi
        self.n, self.n_ch = self.Cn.shape[0], self.L.shape[0]
        self.freqs = np.asarray(freqs, float)
        fini = np.arange(0.0, self.freqs.max() + 4.0 + df, df)
        q = np.full(fini.size, df)
        q[[0, -1]] /= 2
        Kp = spettro.nucleo_hann(self.freqs[:, None] - fini[None], finestra_s) * q
        Kn = spettro.nucleo_hann(self.freqs[:, None] + fini[None], finestra_s) * q
        norma = (Kp + Kn).sum(1)[:, None]
        self.Kp, self.Kn = t(Kp / norma).to(torch.complex128), t(Kn / norma).to(torch.complex128)
        self.w = t(2 * np.pi * fini)
        self.K = self._ritardi(self.w)
        self.v = None                                            # ultimo punto fisso (punto di partenza del prossimo)

    def _ritardi(self, w):
        fase = -w[:, None, None] * self.tau[None]
        return torch.polar(torch.ones_like(fase), fase)

    def contesto(self, f: dict) -> dict:
        W = f["G"] * self.Cn
        return dict(WE=W * (1.0 - f["beta"]), WI=W * f["beta"], spinta=f["spinta"], **f["costanti"])

    # ---------------------------------------------------------------- gemelle
    def su_cpu(self) -> "Rete":
        """Gemella sul processore: punto fisso e stabilita' sono molti calcoli piccoli, li' piu' veloci, e le
        routine di algebra lineare per GPU a lotti (autovalori, determinanti) si sono mostrate fragili."""
        if str(self.device) == "cpu":
            return self
        if getattr(self, "_cpu", None) is None:
            g = copy.copy(self)
            for k in ("Cn", "L", "tau", "w", "K", "Kp", "Kn"):
                setattr(g, k, getattr(self, k).cpu())
            g.device, g.v, g._singola = "cpu", None, None
            self._cpu = g
        return self._cpu

    def in_singola(self) -> "Rete":
        """Gemella in precisione singola: sulla GPU e' molto piu' veloce. Fa solo spettri e Jacobiana."""
        if getattr(self, "_singola", None) is None:
            g = copy.copy(self)
            for k in ("Cn", "w"):
                setattr(g, k, getattr(self, k).to(torch.float32))
            for k in ("L", "K", "Kp", "Kn"):
                setattr(g, k, getattr(self, k).to(torch.complex64))
            self._singola = g
        return self._singola

    # ---------------------------------------------------------------- punto fisso
    def _risolvi(self, v, ctx, passi: int = 500):
        """Continuazione pseudo-transiente: (I/dt + J) delta = residuo. dt piccolo = si segue la dinamica
        (robusto), dt grande = Newton (veloce)."""
        r = self.nodo.residuo(v, ctx)
        uno, dt = torch.eye(v.numel(), dtype=v.dtype, device=v.device), 0.5
        for _ in range(passi):
            if r.abs().max() < 1e-10:
                break
            vn = v - torch.linalg.solve(uno / dt + self.nodo.jacobiana(v, ctx), r)
            rn = self.nodo.residuo(vn, ctx)
            if rn.norm() < 1.2 * r.norm():
                v, r, dt = vn, rn, min(dt * 2.0, 1e12)
            else:
                dt *= 0.25
        if not r.abs().max() < 1e-6:
            raise RuntimeError("punto fisso non trovato")
        return v

    def punto_fisso(self, ctx):
        """Stato di equilibrio, con gradiente (derivata implicita: un passo di Newton dal punto risolto)."""
        with torch.no_grad():
            piccola = self.su_cpu()                              # la ricerca dell'equilibrio si fa sul processore
            senza = {k: v.detach().to(piccola.device) for k, v in ctx.items()}
            zero = self.nodo.punto_iniziale(self.n, piccola.device)
            try:
                v = piccola._risolvi(zero.clone() if self.v is None else self.v.to(piccola.device).clone(), senza)
            except RuntimeError:
                v = piccola._risolvi(zero, senza)
            J = self.nodo.jacobiana(v, senza).to(self.device)
            v = v.to(self.device)
        self.v = v
        return v - torch.linalg.solve(J, self.nodo.residuo(v, ctx))

    def azzera(self):
        self.v = None

    # ---------------------------------------------------------------- spettri e stabilita'
    def _lineare(self, v, ctx, w, K, f):
        k = f["scala_tempo"]
        s = 1j * w[:, None] / k[None]
        return self.nodo.lineare(v, ctx, s, K, k, f["rumore"], self.lettura, self.smussamento_s)

    def spettro_sensori(self, f: dict) -> torch.Tensor:
        """Cross-spettro agli elettrodi (nf, nc, nc), guadagno 1, senza fondo, visto attraverso la finestra dei dati."""
        ctx = self.contesto(f)
        v = self.punto_fisso(ctx)
        return self.spettro_da(v, ctx, f)

    def base_lineare(self, v, ctx, f: dict):
        """(inversa di I - P, soluzione Z) nel punto attuale: con questi la derivata di Z non ripercorre il sistema."""
        P, rumore, _ = self._lineare(v, ctx, self.w, self.K, f)
        uno = torch.eye(self.n, dtype=P.dtype, device=self.device).expand_as(P)
        X = algebra.risolvi(uno - P, torch.cat([torch.diag_embed(rumore).to(P.dtype), uno], dim=-1))
        return X[..., self.n:], X[..., :self.n]

    def spettro_da(self, v, ctx, f: dict, base=None):
        """Cross-spettro ai sensori a equilibrio `v` gia' noto. Senza cicli ne' scritture sul posto:
        si puo' derivare a lotti (vedi fit/jacobiana.py)."""
        P, rumore, R = self._lineare(v, ctx, self.w, self.K, f)
        uno = torch.eye(self.n, dtype=P.dtype, device=self.device)
        A, B = uno - P, torch.diag_embed(rumore)
        if base is None:
            Z = algebra.risolvi(A, B)
        else:                       # stesso valore, e derivata esatta dZ = A^-1 (dB - dA Z) con sole moltiplicazioni
            inversa, Z0 = base
            Z = Z0 + inversa @ (B - A @ Z0)
        if R is not None:
            Z = R @ Z
        Q = self.L @ Z
        Sx = 2.0 * Q @ Q.conj().transpose(1, 2)
        piatto = Sx.reshape(Sx.shape[0], -1)
        return (self.Kp @ piatto + self.Kn @ piatto.conj()).reshape(-1, self.n_ch, self.n_ch)

    def osserva(self, Sx, log_guadagno2, log_fondo, n_epoche):
        """(log PSD per canale, eccesso di sincronia) come li misurerebbe lo stimatore dei dati.
        `n_epoche` = numeri di epoche dei soggetti con cui si confronta."""
        lp, coh = osservazione.osserva(Sx, log_guadagno2, log_fondo)
        q = torch.as_tensor(np.quantile(np.asarray(n_epoche, float), sincronia.QUANTILI), dtype=torch.float64,
                            device=self.device)
        ecc = sincronia.eccesso_modello(coh.imag.abs(), coh.real.clamp(-1, 1), q, torch)
        return lp, ecc

    def stabile(self, f: dict) -> bool:
        """Sempre sul processore (vedi su_cpu)."""
        piccola = self.su_cpu()
        with torch.no_grad():
            f = staccati(f, piccola.device)
            try:
                if piccola is not self:
                    piccola.v = None if self.v is None else self.v.cpu()
                ctx = piccola.contesto(f)
                v = piccola.punto_fisso(ctx)
                self.v = piccola.v.to(self.device)

                def anello(hz):
                    w = torch.as_tensor(2 * np.pi * np.asarray(hz, float), dtype=torch.float64, device=piccola.device)
                    return piccola._lineare(v, ctx, w, piccola._ritardi(w), f)[0]

                return stabilita.conta_instabili(anello, self.nodo.blocchi_locali(v, ctx)) == 0
            except RuntimeError:
                return False


def staccati(f: dict, device=None) -> dict:
    """Copia senza gradiente del dizionario dei valori fisici (eventualmente su un altro dispositivo)."""
    sposta = lambda v: v.detach() if device is None else v.detach().to(device)
    out = {k: sposta(v) for k, v in f.items() if k != "costanti"}
    out["costanti"] = {k: sposta(v) for k, v in f["costanti"].items()}
    return out
