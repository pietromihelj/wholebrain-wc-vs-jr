"""Loader e preprocessing LEMON (occhi chiusi). Parte PURA (array) testabile senza dati + parte di I/O con MNE.

Struttura (verificata su sub-010003, vedi memory/teorica.md):
- 61 canali EEG + VEOG, riferimento online FCz (non presente tra i canali), 2500 Hz, ~1008 s;
- 16 blocchi alternati da ~60 s, EC per primo; i marker S210 (occhi chiusi) / S200 (aperti) si ripetono ogni 2 s
  DENTRO il blocco -> ogni marker = una epoca da 2 s; si usa `events.tsv` (nel .vmrk i codici sono rinumerati).
- Preprocessing: scarta la prima epoca di ogni blocco (transitorio), filtro passa-banda, downsample a 250 Hz,
  riferimento medio sui 61 canali (identico al leadfield del modello), rigetto epoche per ampiezza picco-picco.

REGOLE NON ANCORA DECISE (brief: "non inventare, chiedere"): soglie di esclusione canali/epoche e interpolazione.
I valori di default qui sotto sono quelli del QC esplorativo (scripts/01_qc_subject.py) e sono PROPOSTE.
Nessuna funzione di questo modulo e' stata eseguita su dati veri in questo ambiente: l'I/O e' testato solo su un
file BrainVision sintetico (tests/test_lemon.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EC_CODE, EO_CODE = 210, 200
EVENT_TYPES = {"Stimulus/S210": EC_CODE, "Stimulus/S200": EO_CODE}
EPOCH_S = 2.0
FS_TARGET = 250.0
BAND_FILTER = (1.0, 40.0)           # PROPOSTA (QC): l'analisi spettrale usa 2-30 Hz
PTP_THRESHOLD_UV = 150.0            # PROPOSTA (QC): epoche con picco-picco > 150 uV su un canale
Z_THRESHOLD = 3.0                   # PROPOSTA (QC): soglia z robusta per canali anomali


# ----------------------------------------------------------------------------------------------
# parte pura
# ----------------------------------------------------------------------------------------------
def find_blocks(onsets_s: np.ndarray, codes: np.ndarray, gap_s: float = 3.0) -> list[dict]:
    """Blocchi consecutivi con lo stesso codice e marker ravvicinati (< gap_s). Come nel QC."""
    t, c = np.asarray(onsets_s, float), np.asarray(codes)
    blocks, start = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or c[i] != c[i - 1] or t[i] - t[i - 1] > gap_s:
            blocks.append(dict(cond="EC" if c[start] == EC_CODE else "EO", first=start, last=i - 1,
                               start_s=float(t[start]), end_s=float(t[i - 1] + EPOCH_S), n_markers=i - start))
            start = i
    return blocks


def select_epoch_onsets(onsets_s: np.ndarray, codes: np.ndarray, condition: int = EC_CODE,
                        drop_first_per_block: bool = True) -> np.ndarray:
    """Istanti (s) di inizio delle epoche da 2 s della condizione, senza la prima di ogni blocco."""
    onsets_s, codes = np.asarray(onsets_s, float), np.asarray(codes)
    keep = np.ones(len(onsets_s), bool)
    if drop_first_per_block:
        for b in find_blocks(onsets_s, codes):
            keep[b["first"]] = False
    return onsets_s[keep & (codes == condition)]


def cut_epochs(X: np.ndarray, fs: float, onsets_s: np.ndarray, length_s: float = EPOCH_S) -> np.ndarray:
    """Epoche (n_ep, n_ch, n_samp) da X (n_ch, n_t); scarta quelle che sforano la fine del segnale."""
    L = int(round(length_s * fs))
    s0 = np.round(np.asarray(onsets_s) * fs).astype(int)
    s0 = s0[(s0 >= 0) & (s0 + L <= X.shape[1])]
    return np.stack([X[:, s:s + L] for s in s0]) if s0.size else np.empty((0, X.shape[0], L))


def robust_z(v: np.ndarray) -> np.ndarray:
    """z robusto: (v - mediana) / (1.4826 * MAD)."""
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 0 else 1.0)


def flag_bad_channels(X_uv: np.ndarray, fs: float, z_thr: float = Z_THRESHOLD, hf_band=(60.0, 95.0)) -> dict:
    """Canali anomali per (a) ampiezza: z robusto del log10 della deviazione standard, |z| > z_thr;
    (b) rumore ad alta frequenza: z robusto del log10 della potenza in `hf_band`, z > z_thr.
    X_uv: (n_ch, n_t) NON filtrato oltre l'alta frequenza (serve fs >= 2*hf_band[1])."""
    std = X_uv.std(axis=1)
    z_amp = robust_z(np.log10(std))
    from .features import psd
    f, p = psd(X_uv, fs, nperseg=int(2 * fs))
    m = (f >= hf_band[0]) & (f <= hf_band[1])
    z_hf = robust_z(np.log10(p[m].mean(axis=0))) if m.any() else np.zeros(X_uv.shape[0])
    return dict(z_amp=z_amp, z_hf=z_hf, bad=(np.abs(z_amp) > z_thr) | (z_hf > z_thr))


def reject_epochs_ptp(E: np.ndarray, thr_uv: float = PTP_THRESHOLD_UV) -> np.ndarray:
    """Maschera (n_ep,) delle epoche tenute: nessun canale supera `thr_uv` picco-picco."""
    ptp = E.max(axis=2) - E.min(axis=2)
    return ~(ptp > thr_uv).any(axis=1)


def average_reference(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


@dataclass
class SubjectFeatures:
    subject: str
    freqs: np.ndarray            # banda di fit
    log_psd: np.ndarray          # (n_f, n_ch) log PSD, uV^2/Hz
    n_epochs: int
    n_epochs_rejected: int
    bad_channels: list
    fs: float


def subject_features_from_epochs(E_uv: np.ndarray, fs: float, subject: str = "", bad_channels=(),
                                 band=(2.0, 30.0)) -> SubjectFeatures:
    """Log-PSD di un soggetto da epoche gia' pulite (n_ep, n_ch, n_samp) in uV. STESSA funzione di features per i dati simulati."""
    from . import features
    f, p = features.epochs_psd(E_uv, fs)
    m = features.band_mask(f, band)
    return SubjectFeatures(subject, f[m], np.log(p[m]), E_uv.shape[0], 0, list(bad_channels), fs)


# ----------------------------------------------------------------------------------------------
# I/O con MNE (richiede mne; non esercitato su dati veri qui)
# ----------------------------------------------------------------------------------------------
def read_events_tsv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(onset_s, codice) degli eventi S210/S200 da `*_events.tsv` (colonne BIDS `onset`, `trial_type`)."""
    import pandas as pd
    df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    df = df[df.trial_type.isin(EVENT_TYPES)]
    return df.onset.to_numpy(float), df.trial_type.map(EVENT_TYPES).to_numpy(int)


def load_subject_ec(sub_dir: str | Path, fs_target: float = FS_TARGET, band=BAND_FILTER,
                    interpolate_bad: bool = True, ptp_thr_uv: float = PTP_THRESHOLD_UV,
                    z_thr: float = Z_THRESHOLD, montage: str = "fsaverage_1005") -> dict:
    """Soggetto -> epoche EC pulite. Passi (ogni scelta e' un argomento, nessuna nascosta):
    1. legge il BrainVision, VEOG = eog, tiene i 61 EEG;
    2. segnala canali anomali sulle sole epoche EC NON filtrate (ampiezza e rumore 60-95 Hz) e li interpola (se richiesto;
       serve il montaggio per le posizioni) invece di eliminarli, cosi' tutti i soggetti hanno gli stessi 61 canali;
    3. riferimento medio sui 61 canali; filtro passa-banda `band`; resample a `fs_target`;
    4. epoche da 2 s dei blocchi EC (senza la prima di ogni blocco), rigetto per picco-picco.
    Ritorna dict(E=(n_ep, n_ch, n_samp) uV, fs, ch_names, bad, n_total, n_kept, subject)."""
    import mne
    sub_dir = Path(sub_dir)
    sub = sub_dir.name
    vhdr = next(sub_dir.glob("eeg/*_task-resting_eeg.vhdr"))
    ev_path = next(sub_dir.glob("eeg/*_task-resting_events.tsv"))
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    if "VEOG" in raw.ch_names:
        raw.set_channel_types({"VEOG": "eog"})
    eeg = raw.copy().pick("eeg")
    eeg.set_montage(mne.channels.make_standard_montage(montage), verbose=False, on_missing="ignore")
    # canali anomali cercati SOLO nelle epoche a occhi chiusi (dati non filtrati): sull'intera registrazione i battiti
    # di ciglia a occhi aperti e le pause fanno segnare canali frontali che in EC sono normali.
    onsets, codes = read_events_tsv(ev_path)
    onsets_ec = select_epoch_onsets(onsets, codes, EC_CODE) - onsets_to_first_samp_offset(eeg)
    E_raw = cut_epochs(eeg.get_data() * 1e6, eeg.info["sfreq"], onsets_ec)
    if not len(E_raw):
        raise ValueError(f"{sub}: nessuna epoca a occhi chiusi")
    bad = flag_bad_channels(np.concatenate(list(E_raw), axis=1), eeg.info["sfreq"], z_thr)["bad"]
    del E_raw
    bad_names = [c for c, b in zip(eeg.ch_names, bad) if b]
    if interpolate_bad and bad_names:
        eeg.info["bads"] = bad_names
        eeg.interpolate_bads(reset_bads=True, verbose=False)
    eeg.set_eeg_reference("average", projection=False, verbose=False)
    eeg.filter(band[0], band[1], verbose=False)
    eeg.resample(fs_target, verbose=False)
    t0 = onsets_to_first_samp_offset(eeg)
    onsets_ec = select_epoch_onsets(onsets, codes, EC_CODE) - t0
    E = cut_epochs(eeg.get_data() * 1e6, eeg.info["sfreq"], onsets_ec)
    keep = reject_epochs_ptp(E, ptp_thr_uv) if len(E) else np.zeros(0, bool)
    return dict(subject=sub, E=E[keep], fs=eeg.info["sfreq"], ch_names=eeg.ch_names, bad=bad_names,
                n_total=len(E), n_kept=int(keep.sum()))


def onsets_to_first_samp_offset(raw) -> float:
    """Offset (s) tra il tempo di `events.tsv` e il primo campione dell'oggetto Raw (0 se il file non e' stato tagliato)."""
    return float(raw.first_samp) / raw.info["sfreq"] if raw.first_samp else 0.0


def group_log_psd(subjects: list[SubjectFeatures]) -> tuple[np.ndarray, np.ndarray]:
    """(freqs, array (n_soggetti, n_f, n_ch)) dei log-PSD; verifica griglie e canali identici."""
    f0 = subjects[0].freqs
    for s in subjects:
        if s.freqs.shape != f0.shape or not np.allclose(s.freqs, f0):
            raise ValueError(f"griglia di frequenze diversa per {s.subject}")
    return f0, np.stack([s.log_psd for s in subjects])


# ----------------------------------------------------------------------------------------------
# estrazione per gruppo (usata da scripts/05_extract_lemon_features.py)
# ----------------------------------------------------------------------------------------------
def features_on_grid(E_uv: np.ndarray, fs: float, grid_hz: np.ndarray, conn_band=(8.0, 13.0)) -> dict:
    """Log-PSD per canale sui bin ESATTI della griglia (le epoche da 2 s danno bin ogni 0,5 Hz: gli interi ci sono) e
    connettivita' immaginaria in banda, da epoche pulite (n_ep, n_ch, n_samp) in uV. Nessuna interpolazione."""
    from . import connectivity, features
    f, p = features.epochs_psd(E_uv, fs)
    idx = np.array([int(np.argmin(np.abs(f - g))) for g in grid_hz])
    if not np.allclose(f[idx], grid_hz):
        raise ValueError("la griglia richiesta non coincide con i bin di frequenza delle epoche")
    fc, S = features.epochs_cross_spectrum(E_uv, fs)
    return dict(log_psd=np.log(p[idx]), imcoh=connectivity.imag_coherence_band(S, fc, conn_band))


def extract_group_features(subject_dirs: list, grid_hz: np.ndarray, fs_target: float = FS_TARGET, min_epochs: int = 30,
                           verbose: bool = True, on_subject=None, **load_kw) -> dict:
    """Per ogni soggetto: preprocessing EC (`load_subject_ec`) -> feature. Scarta i soggetti con meno di `min_epochs` epoche
    buone (PROPOSTA). Ritorna dict con log_psd (S, F, C), imcoh (S, C, C), freqs, subjects, ch_names, n_epochs, bad,
    skipped (lista di (soggetto, motivo)). Un soggetto che da' errore e' registrato e saltato, non ferma il gruppo."""
    out = dict(log_psd=[], imcoh=[], subjects=[], n_epochs=[], bad=[], skipped=[])
    ch_names = None
    for i, d in enumerate(subject_dirs):
        if on_subject:                                           # avanzamento: (finiti, totale, saltati finora)
            on_subject(i, len(subject_dirs), out["skipped"])
        d = Path(d)
        try:
            r = load_subject_ec(d, fs_target=fs_target, **load_kw)
        except Exception as e:                                   # noqa: BLE001 - un soggetto rotto non ferma il gruppo
            out["skipped"].append((d.name, f"errore: {type(e).__name__}: {e}"))
            continue
        if r["n_kept"] < min_epochs:
            out["skipped"].append((d.name, f"solo {r['n_kept']} epoche buone su {r['n_total']}"))
            continue
        if ch_names is None:
            ch_names = r["ch_names"]
        elif r["ch_names"] != ch_names:
            out["skipped"].append((d.name, "lista canali diversa"))
            continue
        ft = features_on_grid(r["E"], r["fs"], grid_hz)
        out["log_psd"].append(ft["log_psd"]); out["imcoh"].append(ft["imcoh"])
        out["subjects"].append(d.name); out["n_epochs"].append(r["n_kept"]); out["bad"].append(",".join(r["bad"]))
        if verbose:
            print(f"{d.name}: {r['n_kept']}/{r['n_total']} epoche, canali interpolati: {r['bad'] or 'nessuno'}", flush=True)
    if not out["subjects"]:
        raise RuntimeError("nessun soggetto utilizzabile")
    for k in ("log_psd", "imcoh", "n_epochs"):
        out[k] = np.asarray(out[k])
    out.update(freqs=np.asarray(grid_hz, float), ch_names=ch_names)
    return out
