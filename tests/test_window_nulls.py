"""Finestra spettrale applicata al modello e riassunto dei null ripetuti."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import features, pipeline  # noqa: E402
from src.nodes import WilsonCowan, with_params  # noqa: E402


def test_windowed_spectrum_matches_periodogram_expectation_on_narrow_peak():
    T, fs = 2.0, 250.0
    w = np.hanning(int(T * fs))
    d = np.arange(-6, 6.0001, 0.005)
    W = np.abs(np.exp(-2j * np.pi * np.outer(d, np.arange(w.size) / fs)) @ w) ** 2
    W /= W.sum()
    node = WilsonCowan(P=2.0, sigma=1.0)
    fp = node.fixed_points()[0]
    node = with_params(node, time_scale=10.0 / node.modes(fp).freq_hz)          # picco stretto a 10 Hz
    grid = np.arange(2.0, 30.1, 1.0)
    ref = np.array([(W * node.linear_psd(np.abs(f0 - d), fp)).sum() for f0 in grid])
    got = features.windowed_spectrum(lambda f: node.linear_psd(f, fp)[:, None], grid, T)[:, 0]
    assert np.abs(np.log(got / ref)).max() < 0.02


def test_windowed_spectrum_keeps_a_flat_spectrum_flat():
    got = features.windowed_spectrum(lambda f: np.full((len(f), 3), 2.5), np.arange(2.0, 30.1, 1.0), 2.0)
    assert np.allclose(got, 2.5)


def test_summarise_nulls_groups_replicates():
    rows = [dict(nome="modello completo", loss=1.0, conn_pearson=0.5),
            dict(nome="connettoma rimescolato", loss=2.0, conn_pearson=0.1),
            dict(nome="connettoma rimescolato #2", loss=4.0, conn_pearson=0.3)]
    out = pipeline.summarise_nulls(rows)
    assert [r["nome"] for r in out] == ["modello completo", "connettoma rimescolato"]
    assert out[1]["loss"] == 3.0 and out[1]["repliche"] == 2
    assert np.isclose(out[1]["p_loss"], 1 / 3)
