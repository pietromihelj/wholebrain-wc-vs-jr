"""Il modello torch per regione deve dare gli stessi numeri del codice numpy gia' verificato."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import features, regional  # noqa: E402
from src.anatomy import normalize_connectome  # noqa: E402
from src.linear_spectra import transfer_matrix  # noqa: E402
from src.synthetic import synthetic_anatomy  # noqa: E402

FREQS = np.arange(2.0, 30.01, 1.0)


def setup():
    an = synthetic_anatomy(n=6, n_channels=5, seed=1)
    Cn, _ = normalize_connectome(an.C, "mean_strength")
    model = regional.RegionalJR(Cn, an.D, an.L, FREQS)
    rng = np.random.default_rng(0)
    drive = 450.0 * np.exp(rng.normal(0, 0.05, 6))
    ts = np.exp(rng.normal(0, 0.1, 6))
    sigma = np.exp(rng.normal(0, 0.3, 6))
    model.init_fixed_point(50.0, 450.0)
    return an, model, 50.0, drive, ts, sigma


def t(x):
    return torch.as_tensor(np.asarray(x, float), dtype=torch.float64)


def test_cross_spectrum_matches_numpy_with_regional_parameters():
    an, model, G, drive, ts, sigma = setup()
    net = model.network(G, drive, ts)

    def sensor(f):
        Q = an.L @ (transfer_matrix(net, f) * sigma[None, None, :])
        return 2.0 * Q @ np.conj(np.swapaxes(Q, 1, 2))

    reference = features.windowed_spectrum(sensor, FREQS, 2.0, step=0.05, tol=0.05)
    got = model.cross_spectrum(t(G), t(drive), t(ts), t(sigma)).numpy()
    scale = np.sqrt(np.einsum("fii->fi", reference).real)
    err = np.abs(got - reference) / (scale[:, :, None] * scale[:, None, :])
    assert err.max() < 0.01
    assert model.stable(G, drive, ts)


def test_gradient_matches_finite_difference():
    _, model, G, drive, ts, sigma = setup()

    def value(d0):
        S = model.cross_spectrum(t(G), d0, t(ts), t(sigma))
        lp, ic = model.observe(S, t(0.0), t(-12.0))
        return lp.mean() + ic.mean()

    d = t(drive).requires_grad_(True)
    value(d).backward()
    for i in (0, 3):
        h = torch.zeros(6, dtype=torch.float64)
        h[i] = 1e-3
        num = float(value(t(drive) + h) - value(t(drive) - h)) / 2e-3
        assert float(d.grad[i]) == pytest.approx(num, rel=1e-4, abs=1e-9)


def test_expected_abs_matches_estimator_bias():
    """Due segnali indipendenti: coerenza vera 0, ma il modulo stimato su N epoche non e' 0."""
    rng = np.random.default_rng(0)
    n_ep = 100
    x = rng.standard_normal((4000, n_ep, 2)) + 1j * rng.standard_normal((4000, n_ep, 2))
    S = np.einsum("rki,rkj->rij", x, x.conj())
    measured = np.abs(S[:, 0, 1].imag / np.sqrt(S[:, 0, 0].real * S[:, 1, 1].real)).mean()
    expected = float(regional.expected_abs(t(0.0), t(np.sqrt(1 / (2 * n_ep)))))
    assert measured == pytest.approx(expected, rel=0.05)


def test_wc_matches_numpy_with_regional_parameters_and_gradient():
    an = synthetic_anatomy(n=6, n_channels=5, seed=1)
    Cn, _ = normalize_connectome(an.C, "mean_strength")
    model = regional.RegionalWC(Cn, an.D, an.L, FREQS)
    rng = np.random.default_rng(0)
    G, drive = 1.0, 2.5 * np.exp(rng.normal(0, 0.05, 6))
    ts, sigma = np.exp(rng.normal(0, 0.1, 6)), np.exp(rng.normal(0, 0.3, 6))
    model.init_fixed_point(G, 2.5)
    net = model.network(G, drive, ts)

    def sensor(f):
        Q = an.L @ (transfer_matrix(net, f) * sigma[None, None, :])
        return 2.0 * Q @ np.conj(np.swapaxes(Q, 1, 2))

    reference = features.windowed_spectrum(sensor, FREQS, 2.0, step=0.05, tol=0.05)
    got = model.cross_spectrum(t(G), t(drive), t(ts), t(sigma)).numpy()
    scale = np.sqrt(np.einsum("fii->fi", reference).real)
    assert (np.abs(got - reference) / (scale[:, :, None] * scale[:, None, :])).max() < 0.01
    assert model.stable(G, drive, ts)

    def value(d):
        return model.observe(model.cross_spectrum(t(G), d, t(ts), t(sigma)), t(0.0), t(-12.0))[0].mean()

    d = t(drive).requires_grad_(True)
    value(d).backward()
    h = torch.zeros(6, dtype=torch.float64)
    h[2] = 1e-4
    assert float(d.grad[2]) == pytest.approx(float(value(t(drive) + h) - value(t(drive) - h)) / 2e-4, rel=1e-4, abs=1e-9)


def test_w_spec_zero_ignores_the_spectrum():
    """Fit della sola sincronia: il bersaglio dello spettro non deve avere effetto."""
    an = synthetic_anatomy(n=6, n_channels=5, seed=1)
    Cn, _ = normalize_connectome(an.C, "mean_strength")
    ic = np.full((FREQS.size, 5, 5), 0.1)
    out = []
    for level in (-3.0, 4.0):
        model = regional.RegionalJR(Cn, an.D, an.L, FREQS)
        model.init_fixed_point(50.0, 450.0)
        par = regional.Params(6, 50.0, 450.0, 1.0, 1.0, 1e-3)
        regional.fit(model, par, np.full((FREQS.size, 5), level), ic, np.ones(FREQS.size), np.arange(5), n_iter=3, w_spec=0.0)
        out.append(np.concatenate([p.detach().numpy().ravel() for p in par.tensors()]))
    np.testing.assert_allclose(out[0], out[1])
