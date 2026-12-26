import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fitting, lemon, pipeline, plots  # noqa: E402
from src.fitting import FitSpec  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402
from tests.test_features_lemon_nulls import fake_subject  # noqa: E402,F401  (fixture)

FREQS = np.arange(2.0, 30.1, 1.0)


@pytest.mark.slow
def test_scan_time_scale_finds_truth_with_wide_bounds():
    """Con limiti larghi la DE pura si blocca in una valle sbagliata; la scansione della scala temporale la evita."""
    an = synthetic_anatomy(n=6, n_channels=5, seed=5)
    sp = FitSpec(model="wc", anatomy=an, freqs=FREQS)                 # limiti larghi (default)
    truth = dict(G=0.05, drive=1.8, time_scale=0.3)
    tgt = fitting.synthetic_target(sp, truth, 1.0, 0.0)
    r = fitting.fit_group(sp, tgt, maxiter=25, popsize=8, workers=2, scan_time_scale=12)
    assert r.loss < 1e-8
    assert r.theta["time_scale"] == pytest.approx(0.3, rel=1e-2) and r.theta["drive"] == pytest.approx(1.8, rel=1e-2)


@pytest.mark.slow
def test_synthetic_recording_and_analyse_end_to_end_small(tmp_path):
    an = synthetic_anatomy(n=6, n_channels=5, seed=5)
    truth = dict(pipeline.DEFAULT_TRUTH["wc"])
    data = pipeline.synthetic_recording(an, "wc", truth, FREQS, T=40.0, floor=0.0, seed=1)
    assert data["target_log"].shape == (len(FREQS), 5) and data["conn_data"].shape == (5, 5)
    assert 0.0 < data["spectrum_ceiling_loss"] < 1.0
    spec = FitSpec(model="wc", anatomy=an, freqs=FREQS, bounds_preset="proposed")
    res = pipeline.analyse(spec, data, workers=1, maxiter=6, popsize=6, seed=1, do_explore=True, do_nulls=True,
                           explore_kw=dict(factor=1.4, max_steps=6, refit_iter=10), verbose=False)
    s = res["summary"]
    assert s["loss"] < 0.5 and "connectivity" in s and "limits" in s and len(s["nulls"]) == 8
    assert s["nulls"][0]["nome"] == "modello completo"
    run = pipeline.save_run(tmp_path / "run", res, dict(source="test"))
    s2, a2 = pipeline.load_run(run)
    assert s2["theta"]["G"] == s["theta"]["G"] and a2["model_log"].shape == (len(FREQS), 5)
    ex = pipeline.explored_from_summary(s2)
    assert set(ex) == {"G", "drive", "time_scale"} and isinstance(list(ex["G"])[0], int)
    # tutte le figure del run si disegnano e hanno contenuto
    out = tmp_path / "fig"
    plots.fig_spectrum_fit(out / "a.png", a2["freqs"], a2["target_log"], a2["model_log"], a2["weights"])
    plots.fig_connectivity(out / "b.png", a2["conn_data"], a2["conn_model"], ceiling=0.8, null_pearson={"G = 0": 0.0})
    plots.fig_exploration(out / "c.png", ex, s2["theta"])
    plots.fig_nulls(out / "d.png", s2["nulls"], noise_loss=data["spectrum_ceiling_loss"])
    for n in "abcd":
        assert (out / f"{n}.png").stat().st_size > 5000


def test_principle_figures_and_recovery_and_split_half_plots(tmp_path):
    plots.fig_model_scheme(tmp_path / "s.png")
    plots.fig_single_node(tmp_path / "n.png")
    plots.fig_recovery(tmp_path / "r.png", [dict(true_G=0.1, est_G=0.12, true_drive=1.8, est_drive=1.7, true_ts=0.3, est_ts=0.31),
                                             dict(true_G=0.2, est_G=0.15, true_drive=2.0, est_drive=2.1, true_ts=0.4, est_ts=0.38)])
    rng = np.random.default_rng(0)
    plots.fig_split_half(tmp_path / "h.png", rng.normal(size=(10, len(FREQS), 4)), FREQS,
                         dict(losses=rng.random(20) * 0.01, mean=0.005))
    for n in "snrh":
        assert (tmp_path / f"{n}.png").stat().st_size > 5000


def test_extract_group_features_on_fake_subjects(fake_subject, tmp_path):  # noqa: F811
    """Estrazione per gruppo sul file BrainVision sintetico: forma, griglia e feature note (alfa posteriore)."""
    grid = np.arange(2.0, 30.01, 1.0)
    out = lemon.extract_group_features([fake_subject, fake_subject.parent / "sub-nonesiste"], grid, min_epochs=10, verbose=False)
    assert out["log_psd"].shape == (1, len(grid), 10) and out["imcoh"].shape == (1, 10, 10)
    assert len(out["skipped"]) == 1 and out["skipped"][0][0] == "sub-nonesiste"
    ip = [out["ch_names"].index(c) for c in ("O1", "O2", "Oz")]
    p = np.exp(out["log_psd"][0][:, ip]).mean(1)
    assert grid[np.argmax(p)] == 10.0
    z = tmp_path / "f.npz"
    np.savez(z, log_psd=np.repeat(out["log_psd"], 6, 0) + np.random.default_rng(0).normal(scale=0.05, size=(6, len(grid), 10)),
             imcoh=np.repeat(out["imcoh"], 6, 0), freqs=out["freqs"], ch_names=np.array(out["ch_names"]))
    g = pipeline.group_from_features(z, n_rep=10)
    assert g["target_log"].shape == (len(grid), 10) and g["conn_ceiling"] > 0.5 and g["spectrum_ceiling_loss"] < 0.05
