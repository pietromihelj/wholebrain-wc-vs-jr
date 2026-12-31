"""Levenberg-Marquardt riporta verso la soluzione un fit partito poco lontano dai parametri veri."""
import numpy as np
import pytest
import torch

from src.anatomia import carica, connettoma, ritardi
from src.dati import divisione, finti
from src.fit import errore, lm
from src.fit.jacobiana import jacobiana
from src.misure import sincronia, spettro
from src.modello.rete import Rete


def test_lm_riduce_l_errore_di_almeno_dieci_volte(tmp_path):
    an = carica.finta(4, 4, 1)
    rete = Rete("wc", connettoma.prepara(an.C, an.D, "log", "vero", 69), ritardi.prepara(an.D, "veri"), an.L, spettro.FREQS)
    _, veri = finti.modello_vero(rete, "wc", 71)
    f = finti.genera(tmp_path / "d.npz", rete, veri, 40, 100, 69)
    d = divisione.carica(f, tmp_path / "div.json", 69)
    b = errore.bersaglio(d["train"], d["freqs"], errore.tetti(d["meta_a"], d["meta_b"], d["freqs"]))
    par = finti.modello_vero(rete, "wc", 71)[0]
    with torch.no_grad():
        rete.azzera()
        Sx = rete.spettro_sensori(par.fisici())
        par.p["log_fondo"].fill_(float(np.log(0.02 * torch.diagonal(Sx, dim1=1, dim2=2).real.mean().item())))
    lm.scrivi(par, lm.vettore(par) + 0.02 * torch.as_tensor(np.random.default_rng(0).standard_normal(lm.vettore(par).numel())))
    rete.azzera()
    r = lm.residui(rete, par, b)
    assert lm.fit(rete, par, b, 30) < 0.1 * float(r @ r)


@pytest.mark.parametrize("nodo", ["wc", "jr"])
def test_jacobiana_a_lotti_uguale_alle_differenze_finite(nodo):
    an = carica.finta(4, 5, 1)
    rete = Rete(nodo, connettoma.prepara(an.C, an.D, "log", "vero", 69), ritardi.prepara(an.D, "veri"), an.L)
    par, _ = finti.modello_vero(rete, nodo, 3)
    with torch.no_grad():
        rete.azzera()
        lp, ecc = rete.osserva(rete.spettro_sensori(par.fisici()), par.p["log_guadagno2"], par.p["log_fondo"], [230.0])
    i, j = sincronia.coppie(5)
    b = errore.Bersaglio(lp + 0.1, ecc[:, i, j] * 0.9, torch.as_tensor(spettro.pesi(rete.freqs)), (i, j), np.array([230.0]), 0.01, 0.001)
    rete.azzera()
    r = lm.residui(rete, par, b)
    x, v = lm.vettore(par), rete.v.clone()
    attese = torch.zeros((r.numel(), x.numel()), dtype=torch.float64)
    for k in range(x.numel()):
        y = x.clone()
        y[k] += 1e-6
        lm.scrivi(par, y)
        rete.v = v.clone()
        attese[:, k] = (lm.residui(rete, par, b) - r) / 1e-6
    lm.scrivi(par, x)
    rete.v = v
    for precisione, tolleranza in (("doppia", 1e-3), ("singola", 1e-2)):
        J = jacobiana(rete, par, b, 0.0, None, lm.residui_da, 7, precisione)
        assert float((J - attese).norm() / attese.norm()) < tolleranza
