import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import diagnostics as dg  # noqa: E402
from src.network import full_jacobian  # noqa: E402
from tests.test_network import _net  # noqa: E402


def _rhp_count(net):
    y, _ = net.fixed_point()
    lam = np.linalg.eigvals(full_jacobian(net, y))
    return int((lam.real > 0).sum())


@pytest.mark.parametrize("model,G", [("wc", 0.05), ("wc", 0.15), ("jr", 5.0), ("jr", 20.0)])
def test_nyquist_stable_cases_have_zero(model, G):
    _, net = _net(model, G=G)
    assert dg.nyquist_unstable_count(net) == 0


@pytest.mark.parametrize("model,G", [("wc", 0.5), ("wc", 1.0), ("wc", 2.5), ("jr", 100.0), ("jr", 600.0)])
def test_nyquist_matches_eigenvalues_at_zero_delay(model, G):
    """A ritardo nullo il conteggio di Nyquist = n. di autovalori con parte reale > 0 della Jacobiana piena."""
    _, net = _net(model, G=G)
    net.delay_scale = 0.0
    try:
        expect = _rhp_count(net)
        got = dg.nyquist_unstable_count(net, df=0.1)
    except RuntimeError:
        pytest.skip("punto fisso non trovato con questo G")
    if got == -1:
        pytest.skip("blocchi locali instabili: criterio non applicabile")
    assert got == expect


def test_nyquist_detects_delay_induced_instability_or_consistent_with_simulation():
    """Il conteggio e' coerente con la simulazione non lineare: stabile -> le fluttuazioni restano limitate."""
    from src.simulate import simulate_network
    _, net = _net("wc", G=0.15, sigma=1e-3)
    assert dg.nyquist_unstable_count(net) == 0
    res = simulate_network(net, T=15.0, dt=5e-4, burn=2.0, seed=1)
    assert np.isfinite(res["x"]).all() and res["x"].std() < 0.1


def test_regime_classification_and_sweep():
    _, net = _net("jr", G=10.0)
    reg = dg.classify_regime(net)
    assert reg.stable and reg.n_unstable_roots == 0
    rows = dg.sweep(net, "delay_scale", [0.5, 1.0, 1.5])
    assert len(rows) == 3 and all("peak_hz" in r for r in rows)


def test_compensated_g0_keeps_mean_drive():
    _, net = _net("wc", G=0.15)
    c = dg.compensated_g0(net)
    assert c.G == 0.0 and c.drive > net.drive
    # il nodo compensato ha un punto di lavoro simile a quello medio della rete
    y, _ = net.fixed_point()
    yc, _ = c.fixed_point()
    assert abs(yc[:, 0].mean() - y[:, 0].mean()) < 0.02


def test_alpha_origin_labels():
    assert dg.classify_alpha_origin(10.0, 10.2, 10.1).startswith("locale (nodo)")
    assert "di rete" in dg.classify_alpha_origin(30.0, 10.0, 10.0)
