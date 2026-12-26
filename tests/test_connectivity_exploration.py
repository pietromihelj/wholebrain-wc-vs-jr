import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import connectivity, exploration, features, fitting, nulls, observation  # noqa: E402
from src.fitting import FitSpec, fit_group, synthetic_target  # noqa: E402
from src.nodes import WilsonCowan  # noqa: E402
from src.simulate import simulate_network  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402
from tests.test_network import _net  # noqa: E402

FREQS = np.arange(2.0, 30.1, 1.0)
TRUTH = dict(G=0.15, drive=1.8, time_scale=0.3)


# ------------------------------------------------------------------ variabile EEG di WC
def test_wc_observed_variable_E_vs_E_minus_I():
    f = np.array([5.0, 10.0, 20.0])
    a = WilsonCowan(P=1.8, sigma=1.0, time_scale=0.3)
    b = WilsonCowan(P=1.8, sigma=1.0, time_scale=0.3, observe="E-I")
    assert not np.allclose(a.linear_psd(f), b.linear_psd(f))           # non sono equivalenti (brief 5.1)
    assert np.allclose(a.readout, [1, 0]) and np.allclose(b.readout, [1, -1])
    with pytest.raises(ValueError):
        WilsonCowan(observe="x").readout


def test_fit_runs_with_E_minus_I_observable():
    an = synthetic_anatomy(n=8, n_channels=6, seed=5)
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed", node_kw=dict(observe="E-I"))
    tgt = synthetic_target(sp, TRUTH, 1.0, 0.0)
    assert fitting.loss_theta([0.15, 1.8, 0.3], sp, tgt) < 1e-12 < fitting.loss_theta([0.15, 1.8, 0.4], sp, tgt)


# ------------------------------------------------------------------ null geometrico alla stessa scala
def test_geometric_matched_keeps_weight_values_and_orders_by_distance():
    an = synthetic_anatomy(n=30, n_channels=6, seed=3, density=0.5)
    G = nulls.geometric_connectome_matched(an.C, an.D)
    iu = np.triu_indices(30, 1)
    assert np.allclose(np.sort(G[iu][G[iu] > 0]), np.sort(an.C[iu][an.C[iu] > 0]))     # stessi pesi, stessa sparsita'
    assert np.allclose(G, G.T) and np.allclose(np.diag(G), 0)
    d, w = an.D[iu][G[iu] > 0], G[iu][G[iu] > 0]
    assert np.corrcoef(d, w)[0, 1] < -0.5                                              # piu' vicino = piu' forte
    assert d.max() <= np.sort(an.D[iu])[(G[iu] > 0).sum() - 1] + 1e-9                  # sono le coppie piu' vicine


# ------------------------------------------------------------------ connettivita'
def _sens_conn(net, an, gain=1.0, floor=0.0, band=(8.0, 13.0)):
    return connectivity.model_connectivity(net, an.L, gain, floor, band)


def test_model_imag_connectivity_zero_at_g0_and_positive_with_coupling():
    an, net = _net("wc", G=0.0, n=8, seed=1)
    assert _sens_conn(net, an).max() < 1e-9                                            # G=0: zero per costruzione
    net.G = 0.15
    net._fp = None
    c = _sens_conn(net, an)
    assert c.max() > 1e-3 and np.allclose(c, c.T) and np.allclose(np.diag(c), 0)
    net.delay_scale = 0.0                                                              # senza ritardi: molto meno immaginario
    net._fp = None
    assert _sens_conn(net, an).max() < 0.5 * c.max()


def test_floor_lowers_model_connectivity():
    an, net = _net("wc", G=0.15, n=8, seed=1)
    p = observation.component_psd(__import__("src.linear_spectra", fromlist=["x"]).regional_cross_spectrum(net, np.arange(8, 13.1, 0.5)), an.L)
    c0 = _sens_conn(net, an, 1.0, 0.0)
    c1 = _sens_conn(net, an, 1.0, 5 * p.mean())
    assert c1.max() < c0.max()


@pytest.mark.slow
def test_model_connectivity_matches_simulation_topography():
    """La topografia di coerenza immaginaria analitica e' quella della simulazione non lineare (stessi parametri)."""
    an, net = _net("wc", G=0.15, n=8, seed=1, sigma=2e-3)
    res = simulate_network(net, T=300.0, dt=5e-4, burn=3.0, decim=2, seed=3)
    fs = res["fs"]
    eeg = an.L @ res["x"]
    f, S = features.cross_spectrum(eeg, fs, int(4 * fs))
    sim = connectivity.imag_coherence_band(S, f, (8.0, 13.0))
    mod = _sens_conn(net, an)
    sim_c = connectivity.topography_similarity(sim, mod)
    assert sim_c["pearson"] > 0.9


def test_data_connectivity_zero_lag_vs_lagged_and_similarity():
    from scipy.signal import butter, filtfilt
    rng = np.random.default_rng(2)
    fs = 250.0
    n = int(240 * fs)
    b, a = butter(4, [8, 12], btype="band", fs=fs)
    s = filtfilt(b, a, rng.normal(size=n))
    lag = int(round(fs / 10 / 4))
    x = np.vstack([s, s, np.roll(s, lag), np.roll(s, 2 * lag)]) + 0.05 * s.std() * rng.normal(size=(4, n))
    E = np.stack([x[:, i * 500:(i + 1) * 500] for i in range(n // 500)])
    c = connectivity.data_connectivity(E, fs)
    assert c[0, 1] < 0.15 and c[0, 2] > 0.7
    sim = connectivity.topography_similarity(c, c)
    assert sim["pearson"] == pytest.approx(1.0) and sim["spearman"] == pytest.approx(1.0)


def test_connectivity_split_half_reproducibility():
    rng = np.random.default_rng(0)
    base = rng.random((6, 6))
    base = (base + base.T) / 2
    subj = base[None] + 0.05 * rng.normal(size=(40, 6, 6))
    subj = (subj + np.swapaxes(subj, 1, 2)) / 2
    hi = connectivity.split_half_reproducibility(subj, 30, 1)
    lo = connectivity.split_half_reproducibility(rng.normal(size=(40, 6, 6)), 30, 1)
    assert hi["mean"] > 0.9 > abs(lo["mean"]) + 0.3


# ------------------------------------------------------------------ parallelizzazione
def test_loss_is_picklable_and_workers_gives_same_quality():
    an = synthetic_anatomy(n=6, n_channels=5, seed=5)
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed")
    tgt = synthetic_target(sp, TRUTH, 1.0, 0.0)
    L = fitting._Loss(sp, tgt)
    assert pickle.loads(pickle.dumps(L))(np.array([0.15, 1.8, 0.3])) < 1e-12
    x0 = np.array([0.15, 1.8, 0.3]) * 1.1
    r = fit_group(sp, tgt, maxiter=8, popsize=6, x0=x0, workers=2)
    assert r.loss < 1e-6 and r.theta["time_scale"] == pytest.approx(0.3, rel=1e-2)


# ------------------------------------------------------------------ descrizione ed esplorazione dal minimo
def test_describe_solution_fields():
    an = synthetic_anatomy(n=6, n_channels=5, seed=5)
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed")
    d = exploration.describe_solution(sp, TRUTH)
    assert d["stable"] and d["tau_eff_ms"] == pytest.approx(10.0 / 0.3) and 2 <= d["peak_hz"] <= 30
    assert d["stato"][1] == exploration.band_of(d["peak_hz"]) and d["drive_effettivo"] > TRUTH["drive"]
    assert exploration.describe_solution(sp, dict(G=5.0, drive=4.0, time_scale=1.0))["stato"][0] == "instabile"
    assert [exploration.band_of(f) for f in (3, 6, 10, 20)] == ["delta", "theta", "alfa", "beta"]


def test_explore_from_minimum_finds_state_changes_and_reports_limits():
    an = synthetic_anatomy(n=6, n_channels=5, seed=5)
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed")
    tgt = synthetic_target(sp, TRUTH, 1.0, 0.0)
    fit = fit_group(sp, tgt, maxiter=6, popsize=6, x0=np.array([0.15, 1.8, 0.3]), polish=False)
    ex = exploration.explore_from_minimum(sp, tgt, fit, factor=1.3, max_steps=14, refit_iter=15)
    assert set(ex) == {"G", "drive", "time_scale"} and set(ex["G"]) == {1, -1}
    tab = exploration.limits_table(ex)
    assert len(tab) == 6
    # aumentando la scala temporale la frequenza sale: il picco cambia banda prima o poi (o si arriva al limite)
    up = ex["time_scale"][1]
    assert up["limit"] is not None
    assert up["rows"][0]["loss"] < 1e-9                          # si parte dal minimo
    # allontanandosi la loss non migliora (il minimo e' il minimo)
    for o in (ex[k][d] for k in ex for d in ex[k]):
        assert min(r["loss"] for r in o["rows"]) >= o["rows"][0]["loss"] - 1e-9
    # aumentando G oltre un certo punto la rete diventa instabile o cambia stato
    assert ex["G"][1]["limit"] is not None
    # le righe dei cambi di stato sono marcate
    assert any(r["changed"] for o in (ex[k][d] for k in ex for d in ex[k]) for r in o["rows"])
