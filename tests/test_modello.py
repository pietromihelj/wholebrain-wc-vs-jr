"""Il modello: coincide col vecchio dove deve, gradiente, stabilita', livelli dei parametri, simulazione."""
from pathlib import Path

import numpy as np
import pytest
import torch

from src.anatomia import carica, connettoma
from src.dati import finti
from src.misure import spettro
from src.modello import nodo_jr, nodo_wc, simulazione
from src.modello.parametri import LIVELLI, Parametri
from src.modello.rete import NODI, Rete

VECCHIO = np.load(Path(__file__).parent / "riferimento_modello_vecchio.npz")
t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64)


def _fisici(rete, nodo, **cambi):
    n = rete.n
    f = dict(G=t(VECCHIO[f"{nodo}_G"]), beta=torch.zeros((n, n), dtype=torch.float64), spinta=t(VECCHIO[f"{nodo}_drive"]),
             scala_tempo=t(VECCHIO[f"{nodo}_ts"]), rumore=t(VECCHIO[f"{nodo}_sigma"]),
             costanti={k: torch.full((n,), v, dtype=torch.float64) for k, v in rete.nodo.COSTANTI.items()})
    f.update(cambi)
    return f


def _piccola(nodo, **kw):
    an = carica.finta(6, 5, 1)
    return Rete(nodo, connettoma.prepara(an.C, an.D), an.D, an.L, **kw)


@pytest.mark.parametrize("nodo,lettura", [("jr", "y1_y2"), ("wc", "E")])
def test_con_beta_zero_coincide_col_vecchio_modello(nodo, lettura):
    rete = Rete(nodo, VECCHIO["Cn"], VECCHIO["D"], VECCHIO["L"], VECCHIO["freqs"], lettura=lettura)
    with torch.no_grad():
        S = rete.spettro_sensori(_fisici(rete, nodo))
        lp, ecc = rete.osserva(S, t(0.0), t(-12.0), [100, 200, 230])
    assert np.allclose(S.numpy(), VECCHIO[f"{nodo}_S"], rtol=1e-6, atol=1e-12 * np.abs(VECCHIO[f"{nodo}_S"]).max())
    assert np.allclose(lp.numpy(), VECCHIO[f"{nodo}_logpsd"], atol=1e-6)
    # il vecchio dava il valore atteso di |Im C|, il nuovo ne toglie la parte fasulla: ricostruzione
    from src.misure import sincronia
    from src.modello import osservazione
    _, coh = osservazione.osserva(S, t(0.0), t(-12.0))
    q = np.quantile([100, 200, 230], sincronia.QUANTILI)
    b = np.mean([sincronia.parte_fasulla(coh.real.clamp(-1, 1).numpy(), n) for n in q], axis=0)
    fuori = ~np.eye(rete.n_ch, dtype=bool)
    assert np.allclose((ecc.numpy() + b)[:, fuori], VECCHIO[f"{nodo}_ic"][:, fuori], atol=1e-6)


@pytest.mark.parametrize("nodo,lettura", [("wc", "ingresso_netto"), ("wc", "E"), ("jr", "y1_y2"), ("jr", "y1")])
def test_jacobiana_e_stabilita(nodo, lettura):
    rete = _piccola(nodo, lettura=lettura)
    _, veri = finti.modello_vero(rete, nodo)
    ctx = rete.contesto(veri)
    v = rete.punto_fisso(ctx)
    auto = torch.autograd.functional.jacobian(lambda x: rete.nodo.residuo(x, ctx), v)
    assert torch.allclose(rete.nodo.jacobiana(v, ctx), auto, atol=1e-8)
    assert rete.stabile(veri)


@pytest.mark.parametrize("nodo", ["wc", "jr"])
@pytest.mark.parametrize("beta", ["uno", "tipi"])
def test_gradiente_contro_differenze_finite(nodo, beta):
    rete = _piccola(nodo)
    ini = dict(finti.VERITA[nodo], guadagno=1.0, fondo=1e-6)
    livelli = dict(beta=beta, spinta="regione", scala_tempo="regione", rumore="regione", costanti="uno")
    par = Parametri(NODI[nodo], rete.Cn.numpy(), livelli, ini, n_tipi=2)

    def perdita():
        lp, ecc = rete.osserva(rete.spettro_sensori(par.fisici(0.7)), par.p["log_guadagno2"], par.p["log_fondo"], [100])
        return lp.sum() + 1e3 * ecc.sum()

    rete.azzera()
    perdita().backward()
    rng = np.random.default_rng(0)
    for nome, p in par.p.items():
        i = int(rng.integers(p.numel()))
        g = 0.0 if p.grad is None else float(p.grad.reshape(-1)[i])
        with torch.no_grad():
            val = []
            for segno in (1, -1):
                p.reshape(-1)[i] += segno * 1e-5
                val.append(float(perdita()))
                p.reshape(-1)[i] -= segno * 1e-5
        assert g == pytest.approx((val[0] - val[1]) / 2e-5, rel=1e-3, abs=1e-4), nome


@pytest.mark.parametrize("modo", LIVELLI["beta"])
def test_livelli_di_beta(modo):
    rete = _piccola("wc")
    ini = dict(finti.VERITA["wc"], guadagno=1.0, fondo=1e-6)
    par = Parametri(nodo_wc, rete.Cn.numpy(), dict(beta=modo), ini, n_tipi=3)
    b = par.beta(1.0)
    assert b.shape == (6, 6) and bool((b >= 0).all() and (b <= 1).all())
    atteso = dict(zero=0, uno=1, mittente_ricevente=11, tipi=9 + 2 * 6 * 2, connessione=int((rete.Cn > 0).sum()))
    base = Parametri(nodo_wc, rete.Cn.numpy(), dict(beta="zero"), ini)
    assert par.n_liberi() - base.n_liberi() == atteso[modo]
    if modo == "tipi":
        par.indurisci()
        assert set(np.unique(par.appartenenze("beta_ric", 1.0).detach().numpy())) <= {0.0, 1.0}


def test_stato_salvato_e_ricaricato():
    rete = _piccola("jr")
    ini = dict(finti.VERITA["jr"], guadagno=1.0, fondo=1e-6)
    a = Parametri(nodo_jr, rete.Cn.numpy(), dict(beta="tipi", spinta="regione", costanti="regione"), ini)
    a.indurisci()
    b = Parametri(nodo_jr, rete.Cn.numpy(), a.livelli, ini, seed=1)
    b.carica(a.stato(), duro=True)
    assert torch.allclose(a.beta(), b.beta()) and torch.allclose(a.fisici()["spinta"], b.fisici()["spinta"])


@pytest.mark.slow
@pytest.mark.parametrize("nodo,lettura", [("wc", "ingresso_netto"), ("wc", "E"), ("jr", "y1_y2"), ("jr", "y1")])
def test_formula_contro_simulazione_con_beta(nodo, lettura):
    rete = _piccola(nodo, lettura=lettura)
    _, veri = finti.modello_vero(rete, nodo)          # beta = 0.3, regioni diverse
    rete.azzera()
    with torch.no_grad():
        S = rete.spettro_sensori(veri)
    formula = np.log(torch.diagonal(S, dim1=1, dim2=2).real.numpy())
    sim = simulazione.spettro_simulato(rete, veri, durata_s=120.0)
    assert np.corrcoef(formula.ravel(), sim.ravel())[0, 1] > 0.97
    assert np.exp(np.sqrt(np.mean((formula - sim) ** 2))) < 1.25
