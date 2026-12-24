import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nodes import JansenRit, WilsonCowan, with_params  # noqa: E402


@pytest.mark.parametrize("node", [WilsonCowan(P=2.0), WilsonCowan(P=6.0), JansenRit(p=220.0), JansenRit(p=400.0)])
def test_fixed_points_are_equilibria(node):
    fps = node.fixed_points()
    assert len(fps) >= 1
    for fp in fps:
        assert np.abs(node.drift(fp)).max() < 1e-6 * (1 + np.abs(fp).max()) * 1e3


def test_time_scale_scales_frequency_not_damping_or_fixed_point():
    for node in (WilsonCowan(P=3.0), JansenRit(p=400.0)):
        fp1 = node.fixed_points()[0]
        m1 = node.modes(fp1)
        node2 = with_params(node, time_scale=2.5)
        fp2 = node2.fixed_points()[0]
        m2 = node2.modes(fp2)
        assert np.allclose(fp1, fp2)
        assert m2.freq_hz == pytest.approx(2.5 * m1.freq_hz, rel=1e-4)
        assert m2.damping == pytest.approx(m1.damping, rel=1e-3)


def test_jansen_rit_standard_is_alpha_limit_cycle_between_two_hopf():
    jr = JansenRit(p=220.0)
    fp = jr.fixed_points()[0]
    assert not jr.modes(fp).stable and 8 < jr.modes(fp).freq_hz < 13        # oltre Hopf, alfa
    _, y = jr.simulate(fp + np.array([0, 0.5, 0, 0, 0, 0]), T=6.0, dt=1e-4, noise=False, decim=10, burn=3.0)
    o = jr.readout @ y[0]
    assert np.ptp(o) > 1.0                                                   # ciclo limite, non punto fisso
    f = np.fft.rfftfreq(o.size, 1e-3)
    assert 8 < f[np.argmax(np.abs(np.fft.rfft(o - o.mean())))] < 13
    for p in (60.0, 400.0):                                                   # fuori dall'intervallo: ramo alto stabile
        m = with_params(jr, p=p)
        assert m.modes(max(m.fixed_points(), key=lambda y: m.readout @ y)).stable


def test_wilson_cowan_has_stable_focus_then_hopf():
    assert WilsonCowan(P=3.0).modes(WilsonCowan(P=3.0).fixed_points()[0]).stable
    assert WilsonCowan(P=3.0).modes(WilsonCowan(P=3.0).fixed_points()[0]).freq_hz > 20     # fuoco, non nodo
    m = WilsonCowan(P=6.0)
    assert not m.modes(m.fixed_points()[0]).stable                                          # oltre Hopf
    m0 = WilsonCowan(P=0.5)
    assert m0.modes(m0.fixed_points()[0]).freq_hz == 0.0                                    # nodo silente


def _linear_vs_sim(node, target_std, T, runs=6):
    fp = node.fixed_points()[0]
    f = np.linspace(0.05, 300, 6000)
    sd1 = np.sqrt(np.trapezoid(with_params(node, sigma=1.0).linear_psd(f, fp), f))
    node = with_params(node, sigma=target_std / sd1)
    _, y = node.simulate(fp, T=T, dt=5e-4, n_runs=runs, noise=True, decim=2, burn=2.0)
    ro = np.einsum("s,rst->rt", node.readout, y)
    ff, P = welch(ro, fs=1000.0, nperseg=4000, axis=-1)
    Ps, Pl = P.mean(0), node.linear_psd(ff, fp)
    sel = (ff >= 2) & (ff <= 30)
    return ro.std(), np.corrcoef(np.log10(Ps[sel]), np.log10(Pl[sel]))[0, 1], ff[sel][np.argmax(Ps[sel])], ff[sel][np.argmax(Pl[sel])]


def test_linear_spectrum_matches_simulation_jansen_rit():
    std, r, fs_, fl = _linear_vs_sim(JansenRit(p=500.0), 0.03, T=32.0)
    assert r > 0.99 and abs(fs_ - fl) <= 0.5 and 0.8 < std / 0.03 < 1.25


def test_lightly_damped_mode_is_not_destabilised_by_the_integrator():
    # smorzamento ~0.011 (JR, p = 360): con Euler-Maruyama la simulazione ha ampiezza ~25 volte quella lineare.
    std, r, fs_, fl = _linear_vs_sim(JansenRit(p=360.0), 0.03, T=42.0)
    assert 0.7 < std / 0.03 < 1.4 and r > 0.98


def test_linear_spectrum_matches_simulation_wilson_cowan_with_time_scale():
    wc = WilsonCowan(P=1.4)
    k = 10.0 / wc.modes(wc.fixed_points()[0]).freq_hz
    std, r, fs_, fl = _linear_vs_sim(with_params(wc, time_scale=k), 0.001, T=32.0)
    assert r > 0.99 and abs(fs_ - 10.0) <= 0.5 and 0.8 < std / 0.001 < 1.25
