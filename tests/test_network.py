import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import features, observation  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.linear_spectra import hx_bruteforce, regional_cross_spectrum, transfer_matrix  # noqa: E402
from src.network import Network, gradient_time_scale, zero_delay_modes  # noqa: E402
from src.nodes import JansenRit, WilsonCowan  # noqa: E402
from src.simulate import simulate_network  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402

# (modello, drive, G, time_scale): casi in regime stabile, poco smorzato ma non al bordo
CASES = {
    "wc": dict(drive=1.8, G=0.15, time_scale=0.3),
    "jr": dict(drive=400.0, G=20.0, time_scale=0.9),
}


def _net(model, n=6, seed=1, **over):
    an = synthetic_anatomy(n=n, n_channels=5, seed=seed)
    Cn, _ = normalize_connectome(an.C, "mean_strength")
    kw = dict(CASES[model])
    kw.update(over)
    kw.setdefault("sigma", 1.0)
    return an, Network(model=model, Cn=Cn, D=an.D, v=5.0, **kw)


@pytest.mark.parametrize("model", ["wc", "jr"])
def test_g0_matches_single_node_psd(model):
    """Con G=0 ogni regione e' un nodo isolato: la PSD della rete = linear_psd del nodo (nodes.py)."""
    _, net = _net(model, G=0.0)
    f = np.array([4.0, 10.0, 20.0])
    S = regional_cross_spectrum(net, f)
    node = net._node_scalar()
    expect = node.linear_psd(f)                          # sigma = 1
    k = net.time_scale
    # time_scale: la PSD del nodo isolato a time_scale k vale quella di time_scale 1 a f/k, ma con rumore scalato.
    from dataclasses import replace
    node_k = replace(node, time_scale=k)
    expect = node_k.linear_psd(f)
    for i in range(net.n):
        assert np.allclose(np.real(S[:, i, i]), expect, rtol=1e-6)
    assert np.abs(S[:, 0, 1]).max() < 1e-12 * np.abs(S[:, 0, 0]).max()   # nessuna coerenza senza accoppiamento


@pytest.mark.parametrize("model", ["wc", "jr"])
def test_lowrank_formula_equals_full_inverse(model):
    """La formula di Woodbury e l'inversione piena della matrice linearizzata coincidono (con ritardi)."""
    _, net = _net(model)
    f = np.array([2.0, 7.0, 10.0, 25.0])
    assert np.allclose(transfer_matrix(net, f), hx_bruteforce(net, f), rtol=1e-6, atol=1e-12 * 1e3)


@pytest.mark.parametrize("model", ["wc", "jr"])
def test_network_fixed_point_is_equilibrium_and_stable(model):
    _, net = _net(model)
    y, ok = net.fixed_point()
    node = net.node
    inp = net.G * (net.Cn @ node.coupling_output(y))
    scale = 1e3 * (1 + np.abs(y).max())
    assert np.abs(node.drift(y, inp)).max() < 1e-6 * scale
    assert zero_delay_modes(net, y)["stable"]


def test_fixed_point_differs_between_regions_when_coupled():
    """Con accoppiamento la forza in ingresso differisce tra regioni, quindi anche il punto fisso (non e' un artefatto)."""
    _, net = _net("wc", G=0.3)
    y, _ = net.fixed_point()
    assert y[:, 0].std() > 1e-4


@pytest.mark.parametrize("model", ["wc", "jr"])
def test_linear_spectrum_matches_nonlinear_simulation(model):
    """In regime stabile con rumore piccolo, la PSD regionale analitica = quella della simulazione non lineare con ritardi."""
    sig = {"wc": 2e-3, "jr": 0.5}[model]
    _, net = _net(model, sigma=sig)
    T = 120.0 if model == "wc" else 90.0
    res = simulate_network(net, T=T, dt=5e-4, burn=3.0, decim=2, seed=3)
    fs = res["fs"]
    f, p = features.psd(res["x"] - res["x"].mean(axis=1, keepdims=True), fs, nperseg=int(4 * fs))
    S = regional_cross_spectrum(net, f)
    pa = np.real(np.einsum("fii->fi", S))
    m = features.band_mask(f, (2.0, 30.0))
    # media sulle regioni (riduce la varianza di stima): correlazione del log-PSD e picco
    la, ls = np.log(pa[m].mean(1)), np.log(p[m].mean(1))
    assert np.corrcoef(la, ls)[0, 1] > 0.98
    assert abs(f[m][np.argmax(la)] - f[m][np.argmax(ls)]) <= 0.5
    assert abs((la - ls).mean()) < 0.35                   # scala assoluta compatibile (stima rumorosa)


def test_delays_matter_for_cross_spectrum():
    """Cambiando i ritardi cambia il cross-spettro (la fase): se non cambiasse, i ritardi sarebbero ignorati."""
    _, net = _net("wc", G=0.3)
    f = np.array([10.0])
    S1 = regional_cross_spectrum(net, f)
    net.delay_scale = 3.0
    S2 = regional_cross_spectrum(net, f)
    assert np.abs(np.imag(S1 - S2)).max() > 1e-6 * np.abs(S1).max()
    # e il suo modulo diagonale (PSD) cambia poco ma non e' identico
    assert not np.allclose(S1, S2)


def test_gradient_time_scale_properties():
    h = np.random.default_rng(0).normal(size=20)
    assert np.allclose(gradient_time_scale(0.5, 0.0, h), 0.5)
    k = gradient_time_scale(0.5, 0.3, h)
    assert np.corrcoef(h, k)[0, 1] < -0.9          # h alto (associativo) -> k piccolo -> tau lungo (gamma>0)
    assert np.isclose(np.exp(np.log(k).mean()), 0.5)   # la media geometrica resta k0


def test_heterogeneous_time_scale_runs_and_g0_matches_nodes():
    an, net = _net("jr", G=0.0, n=4)
    net.time_scale = np.array([0.6, 0.9, 1.2, 1.5])
    f = np.array([6.0, 12.0])
    S = regional_cross_spectrum(net, f)
    from dataclasses import replace
    node = net._node_scalar()
    for i, k in enumerate(net.time_scale):
        assert np.allclose(np.real(S[:, i, i]), replace(node, time_scale=k).linear_psd(f), rtol=1e-6)


def test_observation_floor_and_reference():
    an = synthetic_anatomy(n=6, n_channels=5, seed=2)
    S_x = np.tile(np.eye(6)[None] * 2.0, (3, 1, 1)).astype(complex)
    S = observation.sensor_cross_spectrum(S_x, an.L, gain=2.0, floor=0.5)
    assert np.allclose(S.sum(axis=1), 0, atol=1e-12)           # average reference: righe sommano a 0
    assert np.allclose(np.real(np.einsum("fcc->fc", S)), observation.sensor_psd(S_x, an.L, 2.0, 0.5))


def test_fit_gain_floor_recovers_known_values():
    rng = np.random.default_rng(0)
    nf, nc = 30, 5
    psd = np.exp(rng.normal(size=(nf, nc)) * 0.8 + np.linspace(2, -1, nf)[:, None])
    g, fl = 1.7, 0.03
    target = np.log(g ** 2 * psd + fl * (1 - 1 / nc))
    w = features.fit_weights(np.linspace(2, 30, nf))
    out = observation.fit_gain_floor(psd, target, w, nc)
    assert out["gain"] == pytest.approx(g, rel=1e-3)
    assert out["floor"] == pytest.approx(fl, rel=1e-2)
    assert out["loss"] < 1e-10
    out0 = observation.fit_gain_floor(psd, np.log(g ** 2 * psd), w, nc, with_floor=False)
    assert out0["gain"] == pytest.approx(g, rel=1e-6)
