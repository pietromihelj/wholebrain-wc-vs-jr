import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import features, fitting, nulls, observation  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.fitting import FitSpec, fit_group, parameter_recovery, synthetic_target  # noqa: E402
from src.network import gradient_time_scale  # noqa: E402
from src.simulate import simulate_network  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402

TRUTH = {"wc": dict(G=0.15, drive=1.8, time_scale=0.3), "jr": dict(G=10.0, drive=400.0, time_scale=0.9)}
FREQS = np.arange(2.0, 30.1, 1.0)


def _spec(model, seed=5, **kw):
    an = synthetic_anatomy(n=8, n_channels=6, seed=seed)
    kw.setdefault("bounds_preset", "proposed")
    return FitSpec(model=model, anatomy=an, freqs=FREQS, **kw)


@pytest.mark.parametrize("model", ["wc", "jr"])
def test_noiseless_recovery_of_dynamic_and_observation_parameters(model):
    """Dati generati dal modello con parametri noti -> il fit li ritrova (partenza nel basin: x0 perturbato del 15%)."""
    sp = _spec(model)
    t = TRUTH[model]
    tgt = synthetic_target(sp, t, gain=1.7, floor=0.0)
    x0 = np.array([t["G"], t["drive"], t["time_scale"]]) * 1.15
    r = fit_group(sp, tgt, maxiter=25, popsize=6, x0=x0)
    assert not r.stuck_at_penalty and r.loss < 1e-6
    assert r.theta["G"] == pytest.approx(t["G"], rel=1e-3)
    assert r.theta["drive"] == pytest.approx(t["drive"], rel=1e-3)
    assert r.theta["time_scale"] == pytest.approx(t["time_scale"], rel=1e-3)
    assert r.gain == pytest.approx(1.7, rel=1e-3)
    assert r.regime.stable


@pytest.mark.slow
def test_recovery_with_estimation_noise_and_floor_reports_floor_share():
    sp = _spec("wc")
    t = TRUTH["wc"]
    p, _ = fitting.predict_psd_dyn(sp, t["G"], t["drive"], t["time_scale"])
    floor_true = 0.5 * p.min() * 1.7 ** 2          # fondo a meta' del minimo della parte dinamica
    tgt = synthetic_target(sp, t, gain=1.7, floor=floor_true, n_segments=300, seed=2)
    x0 = np.array([t["G"], t["drive"], t["time_scale"]]) * 1.1
    r = fit_group(sp, tgt, maxiter=25, popsize=6, x0=x0)
    assert r.theta["time_scale"] == pytest.approx(t["time_scale"], rel=0.1)
    assert 0.0 <= r.floor_share <= 1.0
    assert r.loss < 0.02                              # compatibile col rumore di stima (sd ~ 1/sqrt(300))


def test_unstable_parameters_get_penalty_and_are_reported():
    sp = _spec("wc")
    tgt = synthetic_target(sp, TRUTH["wc"], 1.0, 0.0)
    assert fitting.loss_theta([5.0, 4.0, 1.0], sp, tgt) == fitting.PENALTY      # G enorme: instabile


def test_loss_is_zero_at_truth_and_positive_elsewhere():
    sp = _spec("jr")
    t = TRUTH["jr"]
    tgt = synthetic_target(sp, t, gain=2.0, floor=0.0)
    f0 = fitting.loss_theta([t["G"], t["drive"], t["time_scale"]], sp, tgt)
    f1 = fitting.loss_theta([t["G"], t["drive"], 1.2 * t["time_scale"]], sp, tgt)
    assert f0 < 1e-12 < f1


@pytest.mark.slow
def test_model_recovery_distinguishes_when_nodes_differ():
    """Dati da JR fittati con WC e con JR: JR deve fittare (molto) meglio. Se non fosse cosi', non distinguibili."""
    an = synthetic_anatomy(n=8, n_channels=6, seed=5)
    out = fitting.model_recovery(an, TRUTH["jr"], "jr", n_segments=None, maxiter=15, popsize=6,
                                 spec_kw=dict(freqs=FREQS, bounds_preset="proposed"))
    assert out["jr"].loss < 1e-6
    assert out["wc"].loss > 100 * max(out["jr"].loss, 1e-9)


@pytest.mark.slow
def test_g0_is_a_nested_special_case():
    """Con G=0 la rete e' 'n nodi indipendenti': non e' peggio nei bound ma il fit libero non puo' fare peggio di G=0."""
    sp = _spec("wc")
    tgt = synthetic_target(sp, TRUTH["wc"], 1.0, 0.0)
    sp0 = _spec("wc", bounds={"G": (0.0, 1e-9)})
    r_free = fit_group(sp, tgt, maxiter=20, popsize=6, x0=np.array([0.15, 1.8, 0.3]) * 1.1)
    r_g0 = fit_group(sp0, tgt, maxiter=20, popsize=6)
    assert r_free.loss <= r_g0.loss + 1e-9
    assert r_g0.theta["G"] < 1e-8


def test_null_connectome_and_delay_specs_run_through_the_same_pipeline():
    an = synthetic_anatomy(n=8, n_channels=6, seed=5)
    t = TRUTH["wc"]
    Cs = nulls.shuffled_connectome(an.C, an.D, seed=1)
    for kw in (dict(connectome=Cs), dict(delays_D=nulls.shuffled_delays(an.D, 1)), dict(delay_scale=0.0)):
        sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed", **kw)
        p, net = fitting.predict_psd_dyn(sp, t["G"], t["drive"], t["time_scale"])
        assert p is not None and np.isfinite(p).all()
    # il connettoma null e' normalizzato con lo stesso metodo: forza media in ingresso = 1
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, connectome=Cs, bounds_preset="proposed")
    assert np.isclose(sp.Cn.sum(1).mean(), 1.0)


def test_gradient_fit_recovers_gamma():
    an = synthetic_anatomy(n=8, n_channels=6, seed=5)
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS, fit_gamma=True, bounds_preset="proposed")
    t = dict(TRUTH["wc"], gamma=0.15)
    tgt = synthetic_target(sp, t, gain=1.0, floor=0.0)
    r = fit_group(sp, tgt, maxiter=25, popsize=6, x0=np.array([0.15, 1.8, 0.3, 0.1]))
    assert r.loss < 1e-6 and r.theta["gamma"] == pytest.approx(0.15, abs=0.02)
    # gamma = 0 deve dare lo stesso della baseline
    p0, _ = fitting.predict_psd_dyn(sp, 0.15, 1.8, 0.3, gamma=0.0)
    sp_b = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed")
    pb, _ = fitting.predict_psd_dyn(sp_b, 0.15, 1.8, 0.3)
    assert np.allclose(p0, pb)


def test_split_half_utilities():
    rng = np.random.default_rng(0)
    base = np.linspace(1, -1, 20)[:, None] + np.zeros((20, 4))
    subj = base[None] + 0.3 * rng.normal(size=(40, 20, 4))
    w = features.fit_weights(np.linspace(2, 30, 20))
    ceil = fitting.split_half_ceiling(subj, w, n_rep=30, seed=1)
    # varianza attesa della differenza di due medie di 20 soggetti: 2 * 0.09 / 20 = 0.009
    assert ceil["mean"] == pytest.approx(0.009, rel=0.3)
    pairs = fitting.split_half_subjects(40, 3, seed=1)
    assert all(len(set(a) & set(b)) == 0 and len(a) == 20 for a, b in pairs)
    again = fitting.split_half_subjects(40, 3, seed=1)
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(pairs, again))


@pytest.mark.slow
def test_end_to_end_synthetic_eeg_from_nonlinear_simulation_then_fit():
    """Pipeline completa sintetica (Milestone 2): simulazione NON lineare con ritardi -> leadfield -> log-PSD per canale
    con le stesse feature dei dati reali -> fit LINEARE -> parametri ricuperati (nella tolleranza di un dato rumoroso)."""
    sp = _spec("wc")
    t = TRUTH["wc"]
    net = sp.make_network(t["G"], t["drive"], t["time_scale"])
    net.sigma = 2e-3
    res = simulate_network(net, T=100.0, dt=5e-4, burn=3.0, decim=2, seed=7)
    fs = res["fs"]
    eeg = sp.anatomy.L @ res["x"]
    nper = int(4 * fs)
    f, lp = features.log_psd(eeg, fs, nper, band=(2.0, 30.0))
    # porto la PSD sulla griglia del fit (interpolazione lineare del log-PSD, dichiarata)
    tgt = np.stack([np.interp(FREQS, f, lp[:, c]) for c in range(lp.shape[1])], axis=1)
    x0 = np.array([t["G"], t["drive"], t["time_scale"]]) * 1.2
    r = fit_group(sp, tgt, maxiter=25, popsize=6, x0=x0)
    assert not r.stuck_at_penalty
    assert r.loss < 0.1                                                    # rumore di stima (~25 segmenti) e interpolazione
    # Il fit deve fare almeno bene quanto i parametri veri sullo stesso dato rumoroso (altrimenti l'ottimizzatore e' scarso).
    assert r.loss <= fitting.loss_theta([t["G"], t["drive"], t["time_scale"]], sp, tgt) + 1e-6
    # NOTA (risultato, non difetto): con dati rumorosi G, drive e time_scale NON sono recuperati singolarmente (valle quasi
    # piatta nella loss: osservato G 0.15 -> 0.40, drive 1.8 -> 3.2, time_scale 0.3 -> 0.17 con loss uguale o migliore del vero).
    # Cio' che il dato vincola e' la forma dello spettro: picco e regime.
    assert features.peak_frequency(FREQS, np.exp(r.model_log_psd), (6, 40)) == pytest.approx(
        features.peak_frequency(FREQS, np.exp(tgt), (6, 40)), abs=2.0)


def test_config_roundtrip_matches_code_defaults():
    from src import config
    an = synthetic_anatomy(n=8, n_channels=6, seed=5)
    for model in ("wc", "jr"):
        sp = config.fitspec_from_config(model, an)
        assert sp.v == 5.0 and sp.normalization == "mean_strength" and sp.weight_scheme == "log_freq"
        assert {k: tuple(v) for k, v in fitting.wide_bounds(model).items()} == sp.bounds     # default: limiti larghi
        assert sp.bounds_preset == "wide"
        sp2 = config.fitspec_from_config(model, an, bounds_preset="proposed")
        assert {k: tuple(v) for k, v in fitting.default_bounds(model).items()} == sp2.bounds
        assert sp.freqs[0] == 2.0 and sp.freqs[-1] == 30.0
        # i parametri del nodo dal yaml sono quelli di default del codice (stessa rete -> stesso spettro)
        net = sp.make_network(0.1 if model == "wc" else 5.0, 1.8 if model == "wc" else 400.0, 0.5)
        assert net.node.n_state == (2 if model == "wc" else 6)
    slow = config.fitspec_from_config("wc", an, variant="wc_slow")
    assert slow.bounds["time_scale"] == (0.14, 0.43)
