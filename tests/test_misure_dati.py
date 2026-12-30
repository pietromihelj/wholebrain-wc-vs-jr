"""Misure, anatomia, divisione dei soggetti, pulizia su un file BrainVision finto."""
import importlib.util

import numpy as np
import pytest

from src.anatomia import carica, connettoma, ritardi
from src.dati import divisione, estrazione, pulizia
from src.misure import picco, sincronia, spettro


def test_coerenza_immaginaria_ignora_il_mescolamento_istantaneo():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(200, 1000))
    E = np.stack([s, s + 0.05 * rng.normal(size=s.shape), np.roll(s, 12, axis=1)], axis=1)     # 12 campioni ~ 1/4 di 10 Hz
    f, S = spettro.cross_spettro_epoche(E, 500)
    C = spettro.coerenza(S)[f == 10][0]
    assert abs(C[0, 1].imag) < 0.05 and abs(C[0, 2].imag) > 0.8


def test_parte_fasulla_formula_contro_misura():
    rng = np.random.default_rng(0)
    for re in (0.0, 0.9):
        z = (rng.standard_normal((3000, 2, 100)) + 1j * rng.standard_normal((3000, 2, 100))) / np.sqrt(2)
        a, b = z[:, 0], re * z[:, 0] + np.sqrt(1 - re ** 2) * z[:, 1]
        c = (a * b.conj()).sum(1) / np.sqrt((abs(a) ** 2).sum(1) * (abs(b) ** 2).sum(1))
        assert np.abs(c.imag).mean() == pytest.approx(sincronia.parte_fasulla(re, 100), rel=0.05)


def test_eccesso_dati_nullo_senza_sincronia():
    rng = np.random.default_rng(1)
    im = rng.normal(0, 1, (400, 1, 2, 2))
    n = np.full(400, 50)
    sd = sincronia.incertezza(0.0, 50)
    out = sincronia.eccesso_dati(np.abs(im * sd), np.zeros_like(im), n)
    assert abs(out[0, 0, 1]) < 0.1 * sd and out[0, 0, 0] == 0


def test_picco_sopra_il_fondo():
    f = spettro.FREQS
    fondo = -1.5 * np.log(f)
    x = np.stack([fondo + 1.5 * np.exp(-0.5 * ((f - 10) / 1.5) ** 2), fondo], axis=1)
    p = picco.picchi(f, x)
    assert p[0] == 10 and np.isnan(p[1])
    assert picco.concordanza(f, x, x) == 1.0


def test_connettoma_e_ritardi():
    an = carica.finta(20, 6, 0)
    C, D = an.C, an.D
    S = connettoma.rimescolato(C, D, 1)
    iu = np.triu_indices(20, 1)
    assert ((C > 0).sum(1) == (S > 0).sum(1)).all() and np.allclose(np.sort(C[iu]), np.sort(S[iu])) and not np.allclose(C, S)
    G = connettoma.da_distanza(C, D)
    assert (G > 0).sum() == (C > 0).sum() and np.allclose(G, G.T)
    assert connettoma.prepara(C, D, "lineare").sum(1).mean() == pytest.approx(1.0)
    assert ritardi.prepara(D, "nulli").max() == 0 and np.unique(ritardi.prepara(D, "uguali")[iu]).size == 1


def test_divisione_stabile_e_test_chiuso(tmp_path):
    rng = np.random.default_rng(0)
    sog = [dict(log_psd=rng.normal(size=(29, 3)), imcoh=rng.random((29, 3, 3)), recoh=rng.random((29, 3, 3)), n_epochs=100)
           for _ in range(20)]
    f = tmp_path / "d.npz"
    estrazione.salva(f, sog, [f"s{i}" for i in range(20)], ["a", "b", "c"])
    d = divisione.carica(f, tmp_path / "div.json")
    assert "test" not in d and d["train"].n_epoche.size == 10 and d["validazione"].n_epoche.size == 5
    assert d["meta_a"].n_epoche.size == 5
    prima = (tmp_path / "div.json").read_text()
    assert divisione.carica(f, tmp_path / "div.json", seed=1, apri_test=True)["test"].n_epoche.size == 5
    assert (tmp_path / "div.json").read_text() == prima


def test_pulizia_blocchi_epoche_canali():
    on = np.concatenate([np.arange(6, 66, 2.0), np.arange(66, 126, 2.0), np.arange(126, 186, 2.0)])
    codici = np.array([210] * 30 + [200] * 30 + [210] * 30)
    assert [b["cond"] for b in pulizia.find_blocks(on, codici)] == ["EC", "EO", "EC"]
    assert pulizia.select_epoch_onsets(on, codici, 210).size == 58
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, int(60 * 250))) * 8
    X[3] *= 12
    X[7] *= 0.02
    out = pulizia.flag_bad_channels(X, 250.0, z_thr=3.0)
    assert out["bad"][3] and out["bad"][7] and out["bad"].sum() == 2


@pytest.fixture(scope="module")
def lemon_finto(tmp_path_factory):
    mne = pytest.importorskip("mne")
    pytest.importorskip("pybv")
    import pandas as pd
    base = tmp_path_factory.mktemp("lemon")
    fs = 500.0
    nomi = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2", "Oz", "C3", "C4"]
    rng = np.random.default_rng(0)
    t = np.arange(int(160 * fs)) / fs
    for sid in ("sub-000001", "sub-000002"):
        (base / sid / "eeg").mkdir(parents=True)
        x = rng.normal(size=(len(nomi) + 1, t.size)) * 5e-6
        ec = (t // 40) % 2 == 0
        for i, n in enumerate(nomi):
            if n in ("O1", "O2", "Oz", "Pz"):
                x[i] += ec * 8e-6 * np.sin(2 * np.pi * 10 * t)
        x[nomi.index("C3")] *= 30                          # canale guasto, da interpolare
        info = mne.create_info(nomi + ["VEOG"], fs, ["eeg"] * len(nomi) + ["eog"])
        mne.export.export_raw(base / sid / "eeg" / f"{sid}_task-resting_eeg.vhdr", mne.io.RawArray(x, info, verbose=False),
                              fmt="brainvision", overwrite=True, verbose=False)
        on = np.arange(2.0, 156, 2.0)
        tipo = np.where((on // 40) % 2 == 0, "Stimulus/S210", "Stimulus/S200")
        pd.DataFrame({"onset": on, "duration": 0.0, "trial_type": tipo}).to_csv(
            base / sid / "eeg" / f"{sid}_task-resting_events.tsv", sep="\t", index=False)
    (base / "lista.txt").write_text("sub-000001\nsub-000002\n", encoding="utf-8")
    return base


def test_estrazione_da_brainvision_finto(lemon_finto, tmp_path):
    nomi, saltati = estrazione.estrai_lemon(lemon_finto, lemon_finto / "lista.txt", tmp_path / "m.npz", minimo_epoche=20,
                                          remove_eyes=importlib.util.find_spec("sklearn") is not None)
    assert nomi == ["sub-000001", "sub-000002"] and not saltati
    z = np.load(tmp_path / "m.npz")
    assert z["log_psd"].shape == (2, 29, 10) and z["recoh"].shape == (2, 29, 10, 10) and (z["imcoh"] >= 0).all()
    o1 = list(z["ch_names"]).index("O1")
    assert z["freqs"][np.argmax(z["log_psd"][0][:, o1])] == 10
