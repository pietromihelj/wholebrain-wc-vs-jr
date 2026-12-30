"""Ottimi diversi e bacini di attrazione a partire dai risultati di tutte le partenze."""
from __future__ import annotations

import numpy as np

from ..misure import spettro

SOGLIA_EEG = 1.0          # meno della differenza tra due gruppi di persone (errore in unita' di tetto). PROPOSTA
SOGLIA_PARAMETRI = 0.1    # scarto quadratico medio dei logaritmi. PROPOSTA


def distanze(risultati: list, freqs, tetto) -> tuple[np.ndarray, np.ndarray]:
    """(distanza tra gli EEG, distanza tra i parametri) per ogni coppia di partenze."""
    z = [np.load(r["vettori"]) for r in risultati]
    w = spettro.pesi(freqs)
    n = len(z)
    D_eeg, D_par = np.zeros((n, n)), np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            i, j = np.triu_indices(z[a]["eccesso"].shape[1], 1)
            s = w @ ((z[a]["log_psd"] - z[b]["log_psd"]) ** 2).mean(1) / tetto[0]
            y = w @ ((z[a]["eccesso"][:, i, j] - z[b]["eccesso"][:, i, j]) ** 2).mean(1) / tetto[1]
            D_eeg[a, b] = D_eeg[b, a] = s + y
            scarti = [np.mean((np.log(z[a][k] + 1e-9) - np.log(z[b][k] + 1e-9)) ** 2)
                      for k in ("G", "spinta", "scala_tempo", "rumore")]
            scarti.append(np.mean((z[a]["beta"] - z[b]["beta"]) ** 2))
            D_par[a, b] = D_par[b, a] = float(np.sqrt(np.mean(scarti)))
    return D_eeg, D_par


def gruppi(vicini: np.ndarray) -> list[list[int]]:
    """Componenti connesse della matrice booleana `vicini`."""
    da_fare, out = set(range(len(vicini))), []
    while da_fare:
        coda, gruppo = [min(da_fare)], []
        da_fare.discard(coda[0])
        while coda:
            a = coda.pop()
            gruppo.append(a)
            nuovi = [b for b in list(da_fare) if vicini[a, b]]
            for b in nuovi:
                da_fare.discard(b)
            coda += nuovi
        out.append(sorted(gruppo))
    return out


def analizza(risultati: list, freqs, tetto) -> dict:
    D_eeg, D_par = distanze(risultati, freqs, tetto)
    ottimi = gruppi((D_eeg < SOGLIA_EEG) & (D_par < SOGLIA_PARAMETRI))
    stesso_eeg = gruppi(D_eeg < SOGLIA_EEG)
    righe = []
    for k, g in enumerate(sorted(ottimi, key=lambda g: min(risultati[i]["train"]["punteggio"] for i in g))):
        migliore = min(g, key=lambda i: risultati[i]["train"]["punteggio"])
        righe.append(dict(ottimo=k, partenze=len(g), bacino=len(g) / len(risultati),
                          punteggio_train=risultati[migliore]["train"]["punteggio"],
                          punteggio_validazione=risultati[migliore]["validazione"]["punteggio"],
                          numeri=", ".join(str(risultati[i]["numero"]) for i in g)))
    return dict(ottimi=righe, n_ottimi=len(ottimi), n_eeg_diversi=len(stesso_eeg), D_eeg=D_eeg, D_par=D_par)
