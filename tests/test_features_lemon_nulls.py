import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import features, lemon, nulls  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402


# ------------------------------------------------------------------ features
def _alpha_signal(fs=250.0, T=120.0, f0=10.0, amp=2.0, n_ch=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(T * fs)) / fs
    x = rng.normal(size=(n_ch, t.size))
    x += amp * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6.28, (n_ch, 1)))
    return x, fs


def test_psd_integrates_to_variance_and_finds_peak():
    x, fs = _alpha_signal()
    f, p = features.psd(x, fs, nperseg=int(4 * fs))
    df = f[1] - f[0]
    var_est = p.sum(axis=0) * df
    assert np.allclose(var_est, x.var(axis=1), rtol=0.05)         # unilaterale: integra alla varianza
    assert abs(features.peak_frequency(f, p, (6, 14)) - 10.0) <= 0.25


def test_psd_white_noise_level():
    rng = np.random.default_rng(1)
    fs, s = 250.0, 2.0
    x = rng.normal(scale=s, size=(2, int(200 * fs)))
    f, p = features.psd(x, fs, nperseg=500)
    assert np.allclose(p[5:-5].mean(), 2 * s ** 2 / fs, rtol=0.05)  # densita' unilaterale = 2 sigma^2 / fs


def test_cross_spectrum_diagonal_equals_psd_and_hermitian():
    x, fs = _alpha_signal()
    f, S = features.cross_spectrum(x, fs, 500)
    f2, p = features.psd(x, fs, 500)
    assert np.allclose(np.real(np.einsum("fii->fi", S)), p)
    assert np.allclose(S, np.conj(np.swapaxes(S, 1, 2)))


def test_imaginary_coherence_zero_lag_vs_lagged():
    """Copia a lag zero -> coerenza immaginaria ~0 (volume conduction); copia ritardata di un quarto di periodo -> ~1."""
    rng = np.random.default_rng(2)
    fs = 250.0
    n = int(300 * fs)
    s = rng.normal(size=n)
    from scipy.signal import butter, filtfilt
    b, a = butter(4, [8, 12], btype="band", fs=fs)
    s = filtfilt(b, a, s)
    lag = int(round(fs / 10 / 4))                                # 1/4 periodo a 10 Hz
    x = np.vstack([s + 0.05 * rng.normal(size=n) * s.std(), s + 0.05 * rng.normal(size=n) * s.std(),
                   np.roll(s, lag) + 0.05 * rng.normal(size=n) * s.std()])
    f, S = features.cross_spectrum(x, fs, 500)
    ic = features.abs_imag_coherence(S)
    m = features.band_mask(f, (9, 11))
    assert ic[m][:, 0, 1].mean() < 0.15
    assert ic[m][:, 0, 2].mean() > 0.8
    f, d = features.dwpli(x, fs, 500)
    assert d[m][:, 0, 1].mean() < 0.3 and d[m][:, 0, 2].mean() > 0.8


def test_fit_weights_normalized_and_log_scheme_decreases():
    f = np.arange(2.0, 30.1, 1.0)
    for sch in ("log_freq", "uniform"):
        w = features.fit_weights(f, sch)
        assert np.isclose(w.sum(), 1.0)
    w = features.fit_weights(f, "log_freq")
    assert w[0] > w[-1]
    # ogni ottava pesa quasi uguale: 2-4 Hz vs 8-16 Hz
    assert w[(f >= 2) & (f < 4)].sum() == pytest.approx(w[(f >= 8) & (f < 16)].sum(), rel=0.35)


def test_epochs_functions_match_continuous_for_one_segment_layout():
    x, fs = _alpha_signal(T=40.0)
    nper = 500
    E = np.stack([x[:, i * nper:(i + 1) * nper] for i in range(x.shape[1] // nper)])
    f, p1 = features.epochs_psd(E, fs)
    f, p2 = features.psd(x, fs, nper, overlap=0.0)
    assert np.allclose(p1, p2)


# ------------------------------------------------------------------ lemon (parte pura)
def test_find_blocks_and_drop_first():
    on = np.concatenate([np.arange(6, 66, 2.0), np.arange(66, 126, 2.0), np.arange(126, 186, 2.0)])
    codes = np.array([210] * 30 + [200] * 30 + [210] * 30)
    bl = lemon.find_blocks(on, codes)
    assert [b["cond"] for b in bl] == ["EC", "EO", "EC"] and all(b["n_markers"] == 30 for b in bl)
    sel = lemon.select_epoch_onsets(on, codes, 210)
    assert sel.size == 58 and 6.0 not in sel and 126.0 not in sel


def test_cut_epochs_and_rejection_and_reference():
    fs = 100.0
    X = np.random.default_rng(0).normal(size=(3, 1000)) * 10
    X[1, 250:260] += 400                                          # artefatto grande nella seconda epoca
    E = lemon.cut_epochs(X, fs, np.array([0.0, 2.0, 4.0, 9.5]))
    assert E.shape == (3, 3, 200)                                 # l'ultima sfora e viene scartata
    keep = lemon.reject_epochs_ptp(E, 150.0)
    assert keep.tolist() == [True, False, True]
    assert np.allclose(lemon.average_reference(X).sum(axis=0), 0)


def test_flag_bad_channels_finds_noisy_and_flat():
    rng = np.random.default_rng(0)
    fs = 250.0
    X = rng.normal(size=(20, int(60 * fs))) * 8
    X[3] *= 12                                                    # canale rumoroso
    X[7] *= 0.02                                                  # canale quasi piatto
    out = lemon.flag_bad_channels(X, fs, z_thr=3.0)
    assert out["bad"][3] and out["bad"][7] and out["bad"].sum() == 2


# ------------------------------------------------------------------ lemon (I/O su file sintetico)
@pytest.fixture(scope="module")
def fake_subject(tmp_path_factory):
    mne = pytest.importorskip("mne")
    pytest.importorskip("pybv")
    import pandas as pd
    root = tmp_path_factory.mktemp("lemon") / "sub-999999"
    (root / "eeg").mkdir(parents=True)
    fs = 500.0
    names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2", "Oz", "C3", "C4"]
    rng = np.random.default_rng(0)
    dur = 160.0
    t = np.arange(int(dur * fs)) / fs
    data = rng.normal(size=(len(names) + 1, t.size)) * 5e-6
    ec = ((t // 40) % 2 == 0)                                   # blocchi da 40 s: EC, EO, EC, EO
    for i, n in enumerate(names):
        if n in ("O1", "O2", "Oz", "Pz"):
            data[i] += (ec * 8e-6 * np.sin(2 * np.pi * 10 * t))
    data[names.index("C3")] *= 30                                # canale rumoroso da interpolare
    info = mne.create_info(names + ["VEOG"], fs, ["eeg"] * len(names) + ["eog"])
    raw = mne.io.RawArray(data, info, verbose=False)
    mne.export.export_raw(root / "eeg" / "sub-999999_task-resting_eeg.vhdr", raw, fmt="brainvision",
                          overwrite=True, verbose=False)
    onset = np.arange(2.0, dur - 2, 2.0)
    typ = np.where(((onset // 40) % 2) == 0, "Stimulus/S210", "Stimulus/S200")
    pd.DataFrame({"onset": onset, "duration": 0.0, "trial_type": typ}).to_csv(
        root / "eeg" / "sub-999999_task-resting_events.tsv", sep="\t", index=False)
    return root


def test_load_subject_ec_on_fake_brainvision(fake_subject):
    out = lemon.load_subject_ec(fake_subject, fs_target=250.0)
    assert out["fs"] == 250.0 and len(out["ch_names"]) == 10
    assert "C3" in out["bad"]
    assert out["n_total"] > 30 and out["n_kept"] <= out["n_total"]
    f, p = features.epochs_psd(out["E"], out["fs"])
    ip = [out["ch_names"].index(c) for c in ("O1", "O2", "Oz")]
    assert abs(features.peak_frequency(f, p[:, ip], (6, 14)) - 10.0) <= 0.5       # alfa posteriore a 10 Hz
    sf = lemon.subject_features_from_epochs(out["E"], out["fs"], out["subject"], out["bad"])
    assert sf.log_psd.shape == (len(sf.freqs), 10) and np.isfinite(sf.log_psd).all()


# ------------------------------------------------------------------ nulls
def _conn(n=30, seed=0):
    an = synthetic_anatomy(n=n, n_channels=6, seed=seed, density=0.5)
    return an.C, an.D


def test_shuffled_connectome_preserves_degree_weights_symmetry():
    C, D = _conn()
    S = nulls.shuffled_connectome(C, D, seed=1)
    assert np.allclose(S, S.T) and np.allclose(np.diag(S), 0) and (S >= 0).all()
    assert ((C > 0).sum(1) == (S > 0).sum(1)).all()                                  # grado per nodo conservato
    assert np.allclose(np.sort(C[np.triu_indices(30, 1)]), np.sort(S[np.triu_indices(30, 1)]))   # distribuzione pesi
    assert not np.allclose(C, S)                                                      # ma la matrice e' cambiata
    # relazione peso-distanza conservata a livello di rango (correlazione di Spearman tra pesi e distanze degli archi)
    from scipy.stats import spearmanr
    ia = np.triu_indices(30, 1)
    r0 = spearmanr(C[ia][C[ia] > 0], D[ia][C[ia] > 0])[0]
    r1 = spearmanr(S[ia][S[ia] > 0], D[ia][S[ia] > 0])[0]
    assert abs(r0 - r1) < 0.1


def test_shuffled_is_reproducible_and_seed_dependent():
    C, D = _conn()
    assert np.array_equal(nulls.shuffled_connectome(C, D, seed=3), nulls.shuffled_connectome(C, D, seed=3))
    assert not np.array_equal(nulls.shuffled_connectome(C, D, seed=3), nulls.shuffled_connectome(C, D, seed=4))


def test_geometric_and_lambda():
    C, D = _conn()
    W = nulls.geometric_connectome(D, 50.0)
    assert np.allclose(W, W.T) and np.allclose(np.diag(W), 0) and W.max() < 1
    Wd = nulls.geometric_connectome(D, 50.0, density=0.3)
    iu = np.triu_indices(30, 1)
    assert (Wd[iu] > 0).mean() == pytest.approx(0.3, abs=0.02)
    # lambda stimato da pesi che decadono esponenzialmente
    Wexp = np.exp(-D / 40.0) * (np.random.default_rng(0).random(D.shape) < 0.5)
    Wexp = np.triu(Wexp, 1)
    Wexp = Wexp + Wexp.T
    assert nulls.estimate_lambda(Wexp, D) == pytest.approx(40.0, rel=0.05)


def test_delay_nulls():
    _, D = _conn()
    Ds = nulls.shuffled_delays(D, seed=1)
    iu = np.triu_indices(30, 1)
    assert np.allclose(np.sort(Ds[iu]), np.sort(D[iu])) and np.allclose(Ds, Ds.T) and not np.allclose(Ds, D)
    Du = nulls.uniform_delays(D)
    assert np.allclose(Du[iu], D[iu].mean()) and np.allclose(np.diag(Du), 0)
    assert nulls.no_delays(D).max() == 0


def test_gradient_nulls():
    an = synthetic_anatomy(n=30, n_channels=6, seed=3)
    h = an.h
    P = nulls.permuted_gradient(h, 20, seed=1)
    assert P.shape == (20, 30) and np.allclose(np.sort(P, axis=1), np.sort(h))
    # spin: sfera dai centroidi; ogni riga e' una permutazione di h (assegnazione unica) e preserva piu' struttura spaziale di una permutazione
    xyz = an.centroids / np.linalg.norm(an.centroids, axis=1, keepdims=True)
    Sp = nulls.spin_gradients(h, xyz, 20, seed=1)
    assert Sp.shape == (20, 30) and np.allclose(np.sort(Sp, axis=1), np.sort(h))
    pa = nulls.posterior_anterior_map(an.centroids)
    assert abs(pa.mean()) < 1e-12 and pa.std() == pytest.approx(1.0)
    assert nulls.gradient_null_pvalue(5.0, np.arange(100) / 100) == pytest.approx(1 / 101)
