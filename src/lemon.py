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
DETECT_HP_HZ = 1.0                  # i canali anomali si cercano senza derive lente
EOG_CORR_THRESHOLD = 0.5            # componente ICA "degli occhi" se |r| con VEOG (1-10 Hz) supera questo
EOG_MAX_COMPONENTS = 3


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


def find_bad_channels(X_uv: np.ndarray, fs: float, z_thr: float = Z_THRESHOLD) -> np.ndarray:
    """Maschera dei canali anomali su dati gia' passati al passa-alto, in due giri di riferimento medio:
    il primo sulla media di tutti, il secondo sulla media dei soli canali buoni (un canale molto rumoroso non
    contamina gli altri). Senza riferimento medio, i canali vicini a FCz sembrano "piatti" senza esserlo."""
    bad = flag_bad_channels(average_reference(X_uv), fs, z_thr)["bad"]
    good_mean = X_uv[~bad].mean(axis=0, keepdims=True)
    return flag_bad_channels(X_uv - good_mean, fs, z_thr)["bad"]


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


def remove_eye_components(raw, onsets_s: np.ndarray, n_interp: int, corr_thr: float = EOG_CORR_THRESHOLD,
                          seed: int = 69) -> list[float]:
    """ICA sui blocchi (occhi chiusi e aperti: gli ammiccamenti aiutano a isolare la sorgente), toglie da `raw` (modificato
    sul posto) le componenti che seguono il canale VEOG. Ritorna le |r| delle componenti tolte."""
    import mne
    picks = mne.pick_types(raw.info, eeg=True, eog=True)
    ep = cut_epochs(raw.get_data(picks=picks), raw.info["sfreq"], onsets_s)
    seg = mne.io.RawArray(np.concatenate(list(ep), axis=1), mne.pick_info(raw.info, picks), verbose=False)
    n_eeg = len(mne.pick_types(seg.info, eeg=True))
    ica = mne.preprocessing.ICA(n_components=max(min(30, n_eeg - n_interp - 1), 2), method="fastica", random_state=seed, max_iter=500)
    ica.fit(seg, picks="eeg", verbose=False)
    S = ica.get_sources(seg).get_data()
    veog = seg.get_data(picks="eog")[0]
    Z = mne.filter.filter_data(np.vstack([S, veog]), raw.info["sfreq"], 1.0, 10.0, verbose=False)
    r = np.abs(np.corrcoef(Z)[-1, :-1])
    out = [int(i) for i in np.argsort(r)[::-1][:EOG_MAX_COMPONENTS] if r[i] > corr_thr]
    if out:
        ica.apply(raw, exclude=out, verbose=False)
    return [float(r[i]) for i in out]


def load_subject_ec(sub_dir: str | Path, fs_target: float = FS_TARGET, band=BAND_FILTER,
                    interpolate_bad: bool = True, ptp_thr_uv: float = PTP_THRESHOLD_UV,
                    z_thr: float = Z_THRESHOLD, montage: str = "fsaverage_1005", remove_eyes: bool = True) -> dict:
    """Soggetto -> epoche EC pulite. Passi (ogni scelta e' un argomento, nessuna nascosta):
    1. legge il BrainVision, VEOG = eog, tiene i 61 EEG + VEOG;
    2. cerca i canali anomali sulle epoche EC con passa-alto 1 Hz e riferimento medio (`find_bad_channels`) e li
       interpola (serve il montaggio) invece di eliminarli, cosi' tutti i soggetti hanno gli stessi 61 canali;
    3. riferimento medio sui 61 canali; filtro passa-banda `band`; resample a `fs_target`;
    4. ICA: toglie le componenti che seguono il canale degli occhi (`remove_eye_components`);
    5. epoche da 2 s dei blocchi EC (senza la prima di ogni blocco), rigetto per picco-picco.
    Ritorna dict(E=(n_ep, n_ch, n_samp) uV, fs, ch_names, bad, eye_r, n_total, n_kept, subject)."""
    import mne
    sub_dir = Path(sub_dir)
    sub = sub_dir.name
    vhdr = next(sub_dir.glob("eeg/*_task-resting_eeg.vhdr"))
    ev_path = next(sub_dir.glob("eeg/*_task-resting_events.tsv"))
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    has_eog = "VEOG" in raw.ch_names
    if has_eog:
        raw.set_channel_types({"VEOG": "eog"})
    raw.set_montage(mne.channels.make_standard_montage(montage), verbose=False, on_missing="ignore")
    onsets, codes = read_events_tsv(ev_path)
    t0 = onsets_to_first_samp_offset(raw)
    onsets_ec = select_epoch_onsets(onsets, codes, EC_CODE) - t0
    eeg_picks = mne.pick_types(raw.info, eeg=True)
    ch_names = [raw.ch_names[i] for i in eeg_picks]
    hp = mne.filter.filter_data(raw.get_data(picks=eeg_picks), raw.info["sfreq"], DETECT_HP_HZ, None, verbose=False)
    E_det = cut_epochs(hp * 1e6, raw.info["sfreq"], onsets_ec)
    del hp
    if not len(E_det):
        raise ValueError(f"{sub}: nessuna epoca a occhi chiusi")
    bad = find_bad_channels(np.concatenate(list(E_det), axis=1), raw.info["sfreq"], z_thr)
    del E_det
    bad_names = [c for c, b in zip(ch_names, bad) if b]
    if interpolate_bad and bad_names:
        raw.info["bads"] = bad_names
        raw.interpolate_bads(reset_bads=True, verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    raw.filter(band[0], band[1], picks="all", verbose=False)
    raw.resample(fs_target, verbose=False)
    t0 = onsets_to_first_samp_offset(raw)
    eye_r = []
    if has_eog and remove_eyes:
        all_blocks = np.sort(np.concatenate([select_epoch_onsets(onsets, codes, c) for c in (EC_CODE, EO_CODE)])) - t0
        eye_r = remove_eye_components(raw, all_blocks, len(bad_names))
    onsets_ec = select_epoch_onsets(onsets, codes, EC_CODE) - t0
    E = cut_epochs(raw.get_data(picks="eeg") * 1e6, raw.info["sfreq"], onsets_ec)
    keep = reject_epochs_ptp(E, ptp_thr_uv) if len(E) else np.zeros(0, bool)
    return dict(subject=sub, E=E[keep], fs=raw.info["sfreq"], ch_names=ch_names, bad=bad_names, eye_r=eye_r,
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
    full = np.abs(features.imaginary_coherence(S[idx]))              # stessi indici: griglia esatta della PSD
    assert np.allclose(fc[idx], grid_hz)
    full[:, np.arange(full.shape[1]), np.arange(full.shape[1])] = 0.0
    return dict(log_psd=np.log(p[idx]), imcoh=connectivity.imag_coherence_band(S, fc, conn_band),
                imcoh_full=full.astype(np.float32))


def _one_subject(args):
    """Feature di un soggetto, oppure (nome, motivo dello scarto). Funzione di modulo: serve ai processi paralleli."""
    d, grid_hz, fs_target, min_epochs, load_kw = args
    d = Path(d)
    try:
        r = load_subject_ec(d, fs_target=fs_target, **load_kw)
    except Exception as e:                                   # noqa: BLE001 - un soggetto rotto non ferma il gruppo
        return d.name, f"errore: {type(e).__name__}: {e}"
    if r["n_kept"] < min_epochs:
        return d.name, f"solo {r['n_kept']} epoche buone su {r['n_total']}"
    ft = features_on_grid(r["E"], r["fs"], grid_hz)
    return d.name, dict(ft, n_epochs=r["n_kept"], bad=",".join(r["bad"]), ch_names=r["ch_names"], n_eye=len(r["eye_r"]))


def extract_group_features(subject_dirs: list, grid_hz: np.ndarray, fs_target: float = FS_TARGET, min_epochs: int = 30,
                           verbose: bool = True, on_subject=None, workers: int = 1, **load_kw) -> dict:
    """Per ogni soggetto: preprocessing EC (`load_subject_ec`) -> feature. Scarta i soggetti con meno di `min_epochs` epoche
    buone (PROPOSTA). Ritorna dict con log_psd (S, F, C), imcoh (S, C, C, alfa), imcoh_full (S, F, C, C), freqs, subjects,
    ch_names, n_epochs, bad, n_eye, skipped. Un soggetto che da' errore e' registrato e saltato, non ferma il gruppo."""
    from concurrent.futures import ProcessPoolExecutor
    out = dict(log_psd=[], imcoh=[], imcoh_full=[], subjects=[], n_epochs=[], bad=[], n_eye=[], skipped=[])
    jobs = [(str(d), grid_hz, fs_target, min_epochs, load_kw) for d in subject_dirs]
    ex = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    ch_names = None
    for i, (name, r) in enumerate(ex.map(_one_subject, jobs) if ex else map(_one_subject, jobs), 1):
        if isinstance(r, str):
            out["skipped"].append((name, r))
        elif ch_names is not None and r["ch_names"] != ch_names:
            out["skipped"].append((name, "lista canali diversa"))
        else:
            ch_names = r["ch_names"]
            for k in ("log_psd", "imcoh", "imcoh_full", "n_epochs", "bad", "n_eye"):
                out[k].append(r[k])
            out["subjects"].append(name)
            if verbose:
                print(f"{name}: {r['n_epochs']} epoche, interpolati: {r['bad'] or 'nessuno'}, componenti occhi: {r['n_eye']}", flush=True)
        if on_subject:                                           # avanzamento: (finiti, totale, saltati finora)
            on_subject(i, len(jobs), out["skipped"])
    if ex:
        ex.shutdown()
    if not out["subjects"]:
        raise RuntimeError("nessun soggetto utilizzabile")
    for k in ("log_psd", "imcoh", "imcoh_full", "n_epochs", "n_eye"):
        out[k] = np.asarray(out[k])
    out.update(freqs=np.asarray(grid_hz, float), ch_names=ch_names)
    return out
