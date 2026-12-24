"""Vincoli ANATOMICI del modello: etichette DK, leadfield regionale, centroidi e distanze.

Tre categorie da non confondere (brief, sez. 4): qui c'e' SOLO anatomia (atlante, distanze,
leadfield). Dinamica (G, drive, scala temporale) e osservazione (guadagno, fondo) stanno altrove.

Convenzioni:
- Le regioni sono quelle della matrice ENIGMA (DK 68), nomi `L_x` / `R_x`. MNE usa `x-lh` / `x-rh`.
  L'allineamento e' SEMPRE per nome (mai per posizione): MNE ordina i label per nome
  (lh/rh alternati), ENIGMA mette prima le 34 regioni L poi le 34 R.
- Unita': distanze in mm (coordinate di superficie fsaverage, circa MNI); leadfield in unita' di MNE
  (V per A*m): la scala assoluta e' arbitraria perche' c'e' un guadagno globale libero.
- Riferimento EEG del leadfield: average reference (identico a quello che applicheremo ai dati).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MNE_SOURCE_SPACE = "fsaverage-ico-5-src.fif"     # 20484 vertici (10242 per emisfero)
MNE_BEM = "fsaverage-5120-5120-5120-bem-sol.fif"  # BEM a 3 strati (cervello, cranio, scalpo)
MONTAGE = "fsaverage_1005"                         # 10-05 disegnato sulla testa fsaverage
MINDIST_MM = 5.0                                   # scarta sorgenti a < 5 mm dal cranio (default tutorial MNE)


def enigma_to_mne_name(region: str) -> str:
    """'L_bankssts' -> 'bankssts-lh', 'R_insula' -> 'insula-rh'."""
    hemi, name = region.split("_", 1)
    if hemi not in ("L", "R"):
        raise ValueError(f"emisfero non riconosciuto in {region!r}")
    return f"{name}-{'lh' if hemi == 'L' else 'rh'}"


def load_region_names(path: str | Path) -> list[str]:
    """Nomi delle 68 regioni nell'ordine delle righe/colonne della matrice ENIGMA."""
    names = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    if len(names) != 68 or len(set(names)) != 68:
        raise ValueError(f"attese 68 regioni distinte, trovate {len(names)}")
    return names


def load_lemon_channels(lemon_root: str | Path) -> list[str]:
    """Canali EEG di LEMON (esclude VEOG) da `*_channels.tsv`; verifica che siano identici in tutti i soggetti."""
    files = sorted(Path(lemon_root).glob("sub-*/eeg/*_channels.tsv"))
    if not files:
        raise FileNotFoundError(f"nessun channels.tsv sotto {lemon_root}")
    ref = None
    for f in files:
        rows = [l.rstrip("\n").split("\t") for l in open(f, encoding="utf-8-sig")][1:]
        eeg = [r[0] for r in rows if r[1] == "EEG"]
        if ref is None:
            ref = eeg
        elif eeg != ref:
            raise ValueError(f"lista canali diversa in {f}")
    return ref


def _fsaverage():
    import mne
    from mne.datasets import fetch_fsaverage

    fs_dir = Path(fetch_fsaverage(verbose=False))   # scarica solo se manca (~/mne_data)
    return mne, fs_dir, fs_dir.parent


def region_labels(region_names: list[str]):
    """Label MNE (atlante aparc su fsaverage) nello stesso ordine di `region_names`."""
    mne, _, subjects_dir = _fsaverage()
    labels = mne.read_labels_from_annot("fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False)
    by_name = {l.name: l for l in labels}
    missing = [r for r in region_names if enigma_to_mne_name(r) not in by_name]
    if missing:
        raise KeyError(f"regioni ENIGMA senza label MNE: {missing}")
    return [by_name[enigma_to_mne_name(r)] for r in region_names]


def region_centroids(region_names: list[str]) -> np.ndarray:
    """Centroide (media delle coordinate dei vertici sulla superficie *white*) di ogni regione, in mm. Shape (68, 3)."""
    mne, _, subjects_dir = _fsaverage()
    surf = {h: mne.read_surface(subjects_dir / "fsaverage" / "surf" / f"{h}.white")[0] for h in ("lh", "rh")}
    return np.array([surf[l.hemi][l.vertices].mean(axis=0) for l in region_labels(region_names)])


def normalize_connectome(C: np.ndarray, method: str = "mean_strength") -> tuple[np.ndarray, float]:
    """Riscala il connettoma C (n, n) dividendo per un unico numero; ritorna (C_norm, scala).

    - "mean_strength": scala = forza media in ingresso (media delle somme di riga). Con G = 1 un nodo
      medio riceve input 1; le differenze tra nodi restano.
    - "spectral_radius": scala = autovalore massimo di C. G = 1 e' la scala naturale della stabilita'
      lineare (la soglia esatta dipende anche dal guadagno dei nodi).
    Le due scale differiscono solo per una costante (C_norm_B = C_norm_A * mean/radius): se G e' libero,
    il fit e' identico e cambia solo il valore numerico di G: G_B = G_A * radius / mean.
    Il connettoma deve essere simmetrico non negativo. Surrogati e controlli vanno normalizzati con lo
    stesso metodo, cosi' G e' confrontabile.
    """
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not np.allclose(C, C.T) or (C < 0).any():
        raise ValueError("C deve essere quadrata, simmetrica e non negativa")
    if method == "mean_strength":
        scale = C.sum(axis=1).mean()
    elif method == "spectral_radius":
        scale = np.linalg.eigvalsh(C).max()
    else:
        raise ValueError(f"metodo sconosciuto: {method!r}")
    if scale <= 0:
        raise ValueError("scala di normalizzazione nulla")
    return C / scale, float(scale)


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Distanze euclidee (n, n) tra punti (n, 3)."""
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def region_leadfield(region_names: list[str], ch_names: list[str]):
    """Leadfield regionale L (n_canali, 68): media, su ogni regione DK, delle colonne dei dipoli
    normali alla superficie (orientazione fissa), con average reference.

    Ritorna (L, n_vertici_per_regione). Un dipolo per vertice; la media assume che tutta la regione
    sia attiva in modo uniforme (ipotesi forte, da dichiarare). Le cancellazioni nei solchi restano.
    """
    mne, fs_dir, _ = _fsaverage()
    src = mne.read_source_spaces(fs_dir / "bem" / MNE_SOURCE_SPACE, verbose=False)
    info = mne.create_info(list(ch_names), sfreq=250.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose=False)
    fwd = mne.make_forward_solution(
        info, trans="fsaverage", src=src, bem=fs_dir / "bem" / MNE_BEM,
        eeg=True, meg=False, mindist=MINDIST_MM, verbose=False,
    )
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, verbose=False)
    gain = fwd["sol"]["data"]                      # (n_canali, n_sorgenti): lh poi rh
    gain = gain - gain.mean(axis=0, keepdims=True)  # average reference
    vertno = [s["vertno"] for s in fwd["src"]]
    offset = [0, len(vertno[0])]
    L = np.zeros((len(ch_names), len(region_names)))
    n_vert = np.zeros(len(region_names), dtype=int)
    for j, lab in enumerate(region_labels(region_names)):
        h = 0 if lab.hemi == "lh" else 1
        common = np.intersect1d(lab.vertices, vertno[h])
        if common.size == 0:
            raise ValueError(f"nessun vertice sorgente nella regione {lab.name}")
        cols = np.searchsorted(vertno[h], common) + offset[h]
        L[:, j] = gain[:, cols].mean(axis=1)
        n_vert[j] = common.size
    return L, n_vert
