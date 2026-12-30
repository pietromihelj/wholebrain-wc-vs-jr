"""La rete oscilla da sola? Criterio di Nyquist CON ritardi (la formula lineare vale solo se la rete e' stabile).

Se ogni regione isolata e' stabile, le radici instabili del sistema sono i giri attorno a zero di
F(f) = det(I - P(f)), con P l'anello di rete. Se una regione isolata e' instabile si dichiara instabile
(criterio prudente). Limite: radici quasi sull'asse immaginario (bordo di Hopf) possono sfuggire: li' la
verifica finale e' la simulazione.
"""
from __future__ import annotations

import numpy as np
import torch


def conta_instabili(anello, blocchi: torch.Tensor, f_max: float = 400.0, df: float = 0.25,
                    punti_max: int = 40000, salto_max: float = 0.6, lotto: int = 512) -> int:
    """`anello(freqs_hz numpy) -> P (nf, n, n)` torch. Ritorna il numero di radici instabili, -1 se non valutabile."""
    if float(torch.linalg.eigvals(blocchi).real.max()) >= 0:
        return -1
    sonda = np.geomspace(1.0, 20000.0, 200)
    norma = torch.linalg.matrix_norm(anello(sonda)).cpu().numpy()           # limite superiore del raggio spettrale
    sopra = np.where(norma >= 0.5)[0]
    f_taglio = 20.0 if sopra.size == 0 else float(sonda[min(sopra.max() + 1, sonda.size - 1)]) * 1.1
    if f_taglio > f_max:
        return -1

    def fase(f):
        out = []
        for i in range(0, f.size, lotto):
            P = anello(f[i:i + lotto])
            uno = torch.eye(P.shape[-1], dtype=P.dtype, device=P.device)
            out.append(torch.angle(torch.linalg.slogdet(uno - P)[0]).cpu().numpy())
        return np.concatenate(out)

    f = np.arange(0.0, f_taglio + df, df)
    ph = fase(f)
    for _ in range(12):
        salto = np.abs(np.angle(np.exp(1j * np.diff(ph))))
        male = np.where(salto > salto_max)[0]
        if male.size == 0 or f.size + male.size > punti_max:
            break
        mezzo = 0.5 * (f[male] + f[male + 1])
        f, ph = np.concatenate([f, mezzo]), np.concatenate([ph, fase(mezzo)])
        ordine = np.argsort(f)
        f, ph = f[ordine], ph[ordine]
    phi = np.unwrap(ph)
    phi = phi - phi[0] + ph[0]
    mu = torch.linalg.eigvals(anello(f[-1:])[0]).cpu().numpy()
    fine = phi[-1] - np.angle(1.0 - mu).sum()
    return max(0, int(round(-(fine - ph[0]) / np.pi)))


def margini(P: torch.Tensor, blocchi: torch.Tensor):
    """Quanto si e' lontani dall'instabilita': (rete (nf, n), regioni (n, m)). 0 = sul bordo.
    rete: |1 - autovalore dell'anello| a ogni frequenza; regioni: smorzamento -Re/|autovalore| di ogni nodo."""
    lam = torch.linalg.eigvals(blocchi)
    return (1.0 - torch.linalg.eigvals(P)).abs(), -lam.real / lam.abs().clamp_min(1e-12)


def penalita_margine(P: torch.Tensor, blocchi: torch.Tensor, soglia: float, smorzamento: float) -> torch.Tensor:
    """Penalita' morbida: nulla lontano dal bordo, 1 per termine sul bordo. Il gradiente si calcola solo sulle
    frequenze e sulle regioni sotto soglia."""
    pen = P.real.new_zeros(())
    with torch.no_grad():
        rete, regioni = margini(P, blocchi)
    vicine = torch.nonzero(rete.amin(1) < soglia).flatten()
    if vicine.numel():
        d = (1.0 - torch.linalg.eigvals(P[vicine])).abs()
        pen = pen + (torch.relu(soglia - d) / soglia).pow(2).sum(1).max()        # la frequenza peggiore
    deboli = torch.nonzero(regioni.amin(1) < smorzamento).flatten()
    if deboli.numel():
        lam = torch.linalg.eigvals(blocchi[deboli])
        z = -lam.real / lam.abs().clamp_min(1e-12)
        pen = pen + (torch.relu(smorzamento - z) / smorzamento).pow(2).sum(1).mean()
    return pen
