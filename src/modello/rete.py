"""La rete: nodi (WC o JR) collegati dal connettoma con ritardi. Spettro agli elettrodi con la formula lineare.

`fisici` e' il dizionario dei valori fisici (tensori) prodotto da `parametri.Parametri.fisici`:
    G (scalare), beta (n, n), spinta (n,), scala_tempo (n,), rumore (n,), costanti: {nome: (n,)}
Il modello e' differenziabile: il gradiente dell'errore rispetto a tutti i parametri si calcola in un colpo.
"""
from __future__ import annotations

import numpy as np
import torch

from ..misure import sincronia, spettro
from . import nodo_jr, nodo_wc, osservazione, stabilita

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
            senza = {k: v.detach() for k, v in ctx.items()}
            parto = self.v if self.v is not None else self.nodo.punto_iniziale(self.n, self.device)
            try:
                v = self._risolvi(parto.clone(), senza)
            except RuntimeError:
                v = self._risolvi(self.nodo.punto_iniziale(self.n, self.device), senza)
            J = self.nodo.jacobiana(v, senza)
        self.v = v
        return v - torch.linalg.solve(J, self.nodo.residuo(v, ctx))

    def azzera(self):
        self.v = None

    # ---------------------------------------------------------------- spettri e stabilita'
    def _lineare(self, v, ctx, w, K, f):
        k = f["scala_tempo"]
        s = (1j * w[:, None] / k[None]).to(torch.complex128)
        return self.nodo.lineare(v, ctx, s, K, k, f["rumore"], self.lettura, self.smussamento_s)

    def spettro_sensori(self, f: dict) -> torch.Tensor:
        """Cross-spettro agli elettrodi (nf, nc, nc), guadagno 1, senza fondo, visto attraverso la finestra dei dati."""
        ctx = self.contesto(f)
        v = self.punto_fisso(ctx)
        P, rumore, R = self._lineare(v, ctx, self.w, self.K, f)
        self.anello = (P, self.nodo.blocchi_locali(v, ctx))    # per la penalita' vicino all'instabilita'
        uno = torch.eye(self.n, dtype=torch.complex128, device=self.device)
        Z = torch.linalg.solve(uno - P, torch.diag_embed(rumore))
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
        with torch.no_grad():
            f = staccati(f)
            try:
                ctx = self.contesto(f)
                v = self.punto_fisso(ctx)

                def anello(hz):
                    w = torch.as_tensor(2 * np.pi * np.asarray(hz, float), dtype=torch.float64, device=self.device)
                    return self._lineare(v, ctx, w, self._ritardi(w), f)[0]

                return stabilita.conta_instabili(anello, self.nodo.blocchi_locali(v, ctx)) == 0
            except RuntimeError:
                return False


def staccati(f: dict) -> dict:
    """Copia senza gradiente del dizionario dei valori fisici."""
    out = {k: v.detach() for k, v in f.items() if k != "costanti"}
    out["costanti"] = {k: v.detach() for k, v in f["costanti"].items()}
    return out
