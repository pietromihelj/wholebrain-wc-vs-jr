import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import anatomy  # noqa: E402


def _toy():
    rng = np.random.default_rng(0)
    A = rng.random((6, 6)) * (rng.random((6, 6)) > 0.4)
    C = np.triu(A, 1)
    return C + C.T


def test_mean_strength_gives_unit_mean_input():
    Cn, s = anatomy.normalize_connectome(_toy(), "mean_strength")
    assert np.isclose(Cn.sum(1).mean(), 1.0) and s > 0


def test_spectral_radius_gives_unit_eigenvalue():
    Cn, _ = anatomy.normalize_connectome(_toy(), "spectral_radius")
    assert np.isclose(np.linalg.eigvalsh(Cn).max(), 1.0)


def test_the_two_scales_differ_by_a_constant_and_G_converts():
    C = _toy()
    A, sa = anatomy.normalize_connectome(C, "mean_strength")
    B, sb = anatomy.normalize_connectome(C, "spectral_radius")
    G_A = 0.7
    G_B = G_A * sb / sa                    # stesso modello: G_A*A == G_B*B
    assert np.allclose(G_A * A, G_B * B)


def test_normalization_keeps_relative_structure():
    C = _toy()
    Cn, s = anatomy.normalize_connectome(C)
    assert np.allclose(Cn * s, C)


def test_rejects_asymmetric_and_unknown_method():
    with pytest.raises(ValueError):
        anatomy.normalize_connectome(np.triu(_toy(), 1))
    with pytest.raises(ValueError):
        anatomy.normalize_connectome(_toy(), "row")


def test_enigma_name_mapping():
    assert anatomy.enigma_to_mne_name("L_bankssts") == "bankssts-lh"
    assert anatomy.enigma_to_mne_name("R_insula") == "insula-rh"
