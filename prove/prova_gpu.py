"""Controlli sulla GPU, a sezioni. Di solito si lancia dentro `colab_prova.py` (vedi crea_colab.py); sul PC con la GPU:

    python prove/prova_gpu.py tutto          (controlli, velocita', uno contro due fit)
    python prove/prova_gpu.py solutori       (eliminazione nostra contro la libreria cuSOLVER)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.anatomia import carica, connettoma, ritardi  # noqa: E402
from src.dati import finti  # noqa: E402
from src.fit import errore, lm  # noqa: E402
from src.fit.jacobiana import jacobiana  # noqa: E402
from src.misure import sincronia, spettro  # noqa: E402
from src.modello.rete import Rete  # noqa: E402

GPU = "cuda" if torch.cuda.is_available() else "cpu"
PASSI = 6


def prepara(nodo, regioni, canali, device, beta="uno"):
    an = carica.finta(regioni, canali, 1)
    rete = Rete(nodo, connettoma.prepara(an.C, an.D, "log", "vero", 69), ritardi.prepara(an.D, "veri"), an.L,
                spettro.FREQS, device=device)
    par, _ = finti.modello_vero(rete, nodo, 3)
    with torch.no_grad():
        rete.azzera()
        lp, ecc = rete.osserva(rete.spettro_sensori(par.fisici()), par.p["log_guadagno2"], par.p["log_fondo"], [230.0])
    i, j = sincronia.coppie(canali)
    b = errore.Bersaglio(lp + 0.1, ecc[:, i, j] * 0.9, torch.as_tensor(spettro.pesi(rete.freqs), device=device), (i, j),
                         np.array([230.0]), 0.01, 0.001)
    rete.azzera()
    return rete, par, b


def controlla(cosa, valore, limite):
    print("  %-52s %.2e  (limite %.0e)  %s" % (cosa, valore, limite, "OK" if valore <= limite else "NO <-----"), flush=True)


def confronto():
    print("== Jacobiana: GPU contro processore (6 regioni)")
    for nodo in ("wc", "jr"):
        J = {}
        for device in ("cpu", GPU):
            rete, par, b = prepara(nodo, 6, 5, device)
            lm.residui(rete, par, b)
            J[device] = jacobiana(rete, par, b, 0.0, None, lm.residui_da, 64, "singola").cpu()
        controlla("%s: scarto relativo" % nodo, float((J[GPU] - J["cpu"]).norm() / J["cpu"].norm()), 1e-2)


def solutori():
    print("== sistemi lineari: 137 matrici complesse 68 x 68 in singola")
    from src.modello.algebra import eliminazione
    torch.manual_seed(0)
    A = torch.eye(68, dtype=torch.complex128) - 0.15 * torch.randn(137, 68, 68, dtype=torch.complex128)
    B = torch.randn(137, 68, 136, dtype=torch.complex128)
    vero = torch.linalg.solve(A, B)
    A, B = A.to(torch.complex64).to(GPU), B.to(torch.complex64).to(GPU)

    def misura(nome, f):
        f()                                                   # il primo giro paga l'avvio
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            X = f()
        torch.cuda.synchronize()
        print("  %-28s %.3f s a chiamata" % (nome, (time.time() - t0) / 5), flush=True)
        controlla("%s: scarto dal processore" % nome, float((X.cpu().to(torch.complex128) - vero).norm() / vero.norm()), 1e-3)

    misura("eliminazione nostra", lambda: eliminazione(A, B))
    torch.backends.cuda.preferred_linalg_library("cusolver")
    misura("torch.linalg.solve cuSOLVER", lambda: torch.linalg.solve(A, B))


def passi(nodo, beta="uno"):
    """Un fit breve a 68 regioni: secondi per passo."""
    rete, par, b = prepara(nodo, 68, 61, GPU)
    x = lm.vettore(par)
    lm.scrivi(par, x + 0.02 * torch.as_tensor(np.random.default_rng(0).standard_normal(x.numel()), device=x.device))
    tempi = []
    lm.fit(rete, par, b, PASSI, lotto=64, traccia=lambda *_: tempi.append(time.time()))
    s = (tempi[-1] - tempi[0]) / max(len(tempi) - 1, 1)
    print("SECONDI_PER_PASSO %.3f memoria_GB %.1f" % (s, torch.cuda.max_memory_allocated() / 1e9), flush=True)


def velocita():
    print("== velocita' a 68 regioni, 61 canali: un fit da solo, poi due insieme")
    for nodo in ("wc", "jr"):
        lancia = lambda: subprocess.Popen([sys.executable, __file__, "passi", nodo], stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True)
        esiti = {}
        for quanti in (1, 2):
            processi = [lancia() for _ in range(quanti)]
            uscite = [p.communicate()[0] for p in processi]
            try:
                esiti[quanti] = [float(u.split("SECONDI_PER_PASSO")[1].split()[0]) for u in uscite]
                print("  %s, %d fit: %s s per passo | %s" % (nodo, quanti, esiti[quanti], uscite[0].strip().splitlines()[-1]))
            except (IndexError, ValueError):
                print("  %s, %d fit: FALLITO\n%s" % (nodo, quanti, max(uscite, key=len)[-1500:]))
        if 1 in esiti and 2 in esiti:
            uno, due = esiti[1][0], max(esiti[2])
            print("  %s: guadagno con 2 fit insieme = %.2f volte (2 = ideale, 1 = nessuno)" % (nodo, 2 * uno / due))
            print("  %s: un fit completo (tetto di 9150 passi) da solo: %.1f ore" % (nodo, 9150 * uno / 3600))


if __name__ == "__main__":
    cosa = sys.argv[1] if len(sys.argv) > 1 else "tutto"
    if cosa == "passi":
        passi(sys.argv[2])
    elif cosa == "tutto":
        for c in ("confronto", "solutori", "velocita"):
            if subprocess.run([sys.executable, __file__, c]).returncode:
                print("SEZIONE CADUTA:", c)
    else:
        dict(confronto=confronto, solutori=solutori, velocita=velocita)[cosa]()
