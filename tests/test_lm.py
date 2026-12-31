"""Levenberg-Marquardt riporta verso la soluzione un fit partito poco lontano dai parametri veri."""
import numpy as np
import torch

from src.anatomia import carica, connettoma, ritardi
from src.dati import divisione, finti
from src.fit import errore, lm
from src.misure import spettro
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
