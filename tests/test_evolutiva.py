"""La ricerca evolutiva trova il minimo di una funzione nota."""
import numpy as np

from src.fit.evolutiva import cma_es


def test_trova_il_minimo_di_una_funzione_nota():
    pesi, visti = 10.0 ** (np.arange(4) / 2), []

    def valuta(x):
        visti.append((float(pesi @ (x - 0.3) ** 2), x.copy()))
        return visti[-1][0]

    cma_es(valuta, lambda x: True, np.zeros(4), 0.3, 12, 120, np.random.default_rng(0))
    v, x = min(visti, key=lambda t: t[0])
    assert v < 1e-6 and np.allclose(x, 0.3, atol=1e-3)
