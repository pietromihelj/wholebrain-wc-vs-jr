"""Feature EEG: STESSE funzioni per dati reali e simulati (brief sez. 13).

Convenzioni:
- Input: segnale (n_canali, n_campioni) gia' con il riferimento desiderato (average), frequenza fs in Hz.
- Stima spettrale: finestre di Hann con sovrapposizione 50%, segmenti di `nperseg` campioni, media dei periodogrammi.
  PSD UNILATERALE in unita'^2/Hz (stessa convenzione di nodes.linear_psd e linear_spectra), cioe' integra a varianza.
- Cross-spettro S_ij(f) = media_k X_i(f) conj(X_j(f)) (complesso, stessa normalizzazione della PSD).
- Banda di fit: 2-30 Hz (brief sez. 7).
- Connettivita': coerenza immaginaria (Nolte 2004) e dwPLI (Vinck 2011), mediate in banda.
"""
from __future__ import annotations

import numpy as np

FIT_BAND = (2.0, 30.0)
BANDS = {"delta": (2.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def segment_spectra(x: np.ndarray, fs: float, nperseg: int, overlap: float = 0.5):
    """FFT con finestra di Hann dei segmenti. Ritorna (freqs, X) con X (n_seg, n_canali, n_freq) e il fattore di
    normalizzazione `scale` tale che cross-spettro unilaterale = scale * mean_k X_i conj(X_j) (e x2 sui bin interni)."""
    x = np.asarray(x, float)
    if x.ndim != 2:
        raise ValueError("x deve essere (n_canali, n_campioni)")
    step = max(1, int(round(nperseg * (1 - overlap))))
    starts = np.arange(0, x.shape[1] - nperseg + 1, step)
    if starts.size == 0:
        raise ValueError("segnale piu' corto di nperseg")
    return epochs_spectra(np.stack([x[:, s:s + nperseg] for s in starts]), fs)


def epochs_spectra(E: np.ndarray, fs: float):
    """Come `segment_spectra` ma su epoche gia' tagliate E (n_epoche, n_canali, n_campioni): nessun segmento attraversa
    il confine tra epoche (importante in LEMON: epoche da 2 s selezionate, non contigue)."""
    E = np.asarray(E, float)
    nperseg = E.shape[2]
    win = np.hanning(nperseg)
    X = np.fft.rfft((E - E.mean(axis=2, keepdims=True)) * win, axis=2)
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)
    scale = 1.0 / (fs * (win ** 2).sum())
    return freqs, X, scale


def epochs_psd(E: np.ndarray, fs: float):
    """PSD unilaterale per canale da epoche (n_freq, n_ch)."""
    freqs, X, scale = epochs_spectra(E, fs)
    return freqs, (np.abs(X) ** 2).mean(axis=0).T * _onesided(scale, E.shape[2], len(freqs))[:, None]


def epochs_cross_spectrum(E: np.ndarray, fs: float):
    freqs, X, scale = epochs_spectra(E, fs)
    S = np.einsum("kcf,kdf->fcd", X, X.conj()) / X.shape[0]
    return freqs, S * _onesided(scale, E.shape[2], len(freqs))[:, None, None]


def epochs_dwpli(E: np.ndarray, fs: float):
    freqs, X, _ = epochs_spectra(E, fs)
    return freqs, _dwpli_from_X(X)


def _onesided(scale: float, nperseg: int, n_freq: int) -> np.ndarray:
    f = np.full(n_freq, 2.0 * scale)
    f[0] = scale
    if nperseg % 2 == 0:
        f[-1] = scale
    return f


def cross_spectrum(x: np.ndarray, fs: float, nperseg: int, overlap: float = 0.5):
    """Cross-spettro unilaterale (n_freq, n_ch, n_ch) complesso e freqs."""
    freqs, X, scale = segment_spectra(x, fs, nperseg, overlap)
    S = np.einsum("kcf,kdf->fcd", X, X.conj()) / X.shape[0]
    S = S * _onesided(scale, nperseg, len(freqs))[:, None, None]
    return freqs, S


def psd(x: np.ndarray, fs: float, nperseg: int, overlap: float = 0.5):
    """PSD unilaterale per canale (n_freq, n_ch) e freqs."""
    freqs, X, scale = segment_spectra(x, fs, nperseg, overlap)
    p = (np.abs(X) ** 2).mean(axis=0).T * _onesided(scale, nperseg, len(freqs))[:, None]
    return freqs, p


def band_mask(freqs: np.ndarray, band=FIT_BAND) -> np.ndarray:
    return (freqs >= band[0]) & (freqs <= band[1])


def log_psd(x: np.ndarray, fs: float, nperseg: int, band=FIT_BAND, overlap: float = 0.5):
    """log(PSD) per canale nella banda: (freqs_banda, (n_f, n_ch))."""
    f, p = psd(x, fs, nperseg, overlap)
    m = band_mask(f, band)
    return f[m], np.log(p[m])


def fit_weights(freqs: np.ndarray, scheme: str = "log_freq") -> np.ndarray:
    """Pesi in frequenza per la loss sul log-spettro (brief sez. 7: beta non deve dominare per il numero di bin).
    - "log_freq": w_f proportionale a 1/f (ogni ottava pesa uguale);
    - "uniform": pesi uguali (beta ha 17 Hz di banda contro 6 di theta-alfa, quindi pesa di piu').
    DECISIONE APERTA con Pietro: il default e' una proposta, da dichiarare prima del fit finale."""
    freqs = np.asarray(freqs, float)
    if scheme == "log_freq":
        w = 1.0 / freqs
    elif scheme == "uniform":
        w = np.ones_like(freqs)
    else:
        raise ValueError(f"schema pesi sconosciuto: {scheme!r}")
    return w / w.sum()


def imaginary_coherence(S: np.ndarray) -> np.ndarray:
    """Coerenza immaginaria Im(S_ij)/sqrt(S_ii S_jj), (n_freq, n_ch, n_ch) reale, firmata, antisimmetrica."""
    d = np.sqrt(np.real(np.einsum("fii->fi", S)))
    return np.imag(S) / (d[:, :, None] * d[:, None, :])


def abs_imag_coherence(S: np.ndarray) -> np.ndarray:
    return np.abs(imaginary_coherence(S))


def dwpli(x: np.ndarray, fs: float, nperseg: int, overlap: float = 0.5):
    """Debiased weighted PLI (Vinck 2011) per coppia e frequenza: (freqs, (n_freq, n_ch, n_ch)), valori in [0, 1].
        dwPLI = ( (sum_k Im S_k)^2 - sum_k (Im S_k)^2 ) / ( (sum_k |Im S_k|)^2 - sum_k (Im S_k)^2 )
    con S_k cross-spettro del segmento k. Richiede piu' segmenti (>= 3)."""
    freqs, X, _ = segment_spectra(x, fs, nperseg, overlap)
    return freqs, _dwpli_from_X(X)


def _dwpli_from_X(X: np.ndarray) -> np.ndarray:
    if X.shape[0] < 3:
        raise ValueError("servono almeno 3 segmenti per dwPLI")
    I = np.imag(np.einsum("kcf,kdf->kfcd", X, X.conj()))
    num = I.sum(0) ** 2 - (I ** 2).sum(0)
    den = np.abs(I).sum(0) ** 2 - (I ** 2).sum(0)
    out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return np.clip(out, 0.0, 1.0)


def band_average(freqs: np.ndarray, arr: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Media di `arr` (n_freq, ...) sui bin nella banda."""
    m = band_mask(freqs, band)
    if not m.any():
        raise ValueError(f"nessun bin di frequenza in {band}")
    return arr[m].mean(axis=0)


def peak_frequency(freqs: np.ndarray, p: np.ndarray, band=(6.0, 14.0)) -> float:
    """Frequenza del massimo di una PSD (n_freq,) o media di (n_freq, n_ch) nella banda data."""
    p = np.asarray(p)
    if p.ndim == 2:
        p = p.mean(axis=1)
    m = band_mask(freqs, band)
    return float(freqs[m][np.argmax(p[m])])


def hann_kernel(df: np.ndarray, window_s: float) -> np.ndarray:
    """|trasformata di una finestra di Hann lunga `window_s`|^2 allo scarto di frequenza `df` (Hz), non normalizzata.
    E' la "sfocatura" che la stima spettrale applica allo spettro vero: lobo principale largo +-2/window_s Hz."""
    x = np.abs(np.asarray(df, float)) * window_s
    den = 1.0 - x ** 2
    near = np.abs(den) < 1e-6
    out = np.sinc(x) / np.where(near, 1.0, den)
    return np.where(near, 0.5, out) ** 2


def windowed_spectrum(spectrum, freqs_out, window_s: float, step: float = 0.25, half_width: float = 4.0,
                      tol: float = 0.25, levels: int = 6) -> np.ndarray:
    """Spettro del MODELLO visto attraverso la stessa finestra di Hann usata sui dati (altrimenti i picchi stretti del
    modello non sono confrontabili con quelli, allargati, delle epoche da 2 s).

    `spectrum(f)` -> array (len(f), ...) reale (PSD) o complesso (cross-spettro, con gli ultimi due assi canale x canale).
    La griglia parte con passo `step` e si infittisce dove la potenza cambia di piu' di `tol` (in log) tra due punti vicini,
    cosi' un picco stretto (rete vicina a Hopf) non viene saltato. Frequenze negative: S(-f) ha la stessa potenza."""
    freqs_out = np.asarray(freqs_out, float)
    f = np.arange(0.0, freqs_out.max() + half_width + step, step)
    S = spectrum(f)

    def power(s):
        d = s if s.ndim == 2 else np.einsum("fii->fi", s)
        return np.log(np.abs(d) + 1e-300)

    for _ in range(levels):
        bad = np.where(np.abs(np.diff(power(S), axis=0)).max(axis=1) > tol)[0]
        if bad.size == 0:
            break
        mid = 0.5 * (f[bad] + f[bad + 1])
        f = np.concatenate([f, mid])
        S = np.concatenate([S, spectrum(mid)])
        order = np.argsort(f)
        f, S = f[order], S[order]
    q = np.zeros_like(f)                                   # pesi dei trapezi sulla griglia non uniforme
    q[:-1] += np.diff(f) / 2
    q[1:] += np.diff(f) / 2
    Kp = hann_kernel(freqs_out[:, None] - f[None, :], window_s) * q
    Kn = hann_kernel(freqs_out[:, None] + f[None, :], window_s) * q     # immagine delle frequenze negative
    norm = (Kp + Kn).sum(axis=1)
    if S.ndim == 2:
        return ((Kp + Kn) @ S) / norm[:, None]
    out = np.tensordot(Kp, S, axes=1) + np.tensordot(Kn, np.conj(S), axes=1)
    return out / norm[:, None, None]


def model_log_psd_on_grid(S_eeg_diag: np.ndarray) -> np.ndarray:
    """Log della PSD modello (n_freq, n_ch). Funzione banale ma esplicita: evita di confondere PSD lineare e log."""
    return np.log(S_eeg_diag)
