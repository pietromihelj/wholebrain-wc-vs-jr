"""Null e controlli anatomici (brief sez. 8). Ogni null modifica UN ingrediente e lascia il resto uguale.

Tutti i null restituiscono nuove matrici (non toccano gli input). I connettomi null vanno POI normalizzati
con lo stesso metodo del connettoma vero (`anatomy.normalize_connectome`, lo fa `FitSpec`), altrimenti G
non e' confrontabile. Ogni null va RIFITTATO con lo stesso budget (brief sez. 8): qui si costruiscono solo gli
input; il confronto e' in `fitting.py` / `scripts/`.

Null di connettoma:
- `shuffled_connectome`: rewiring con scambi di archi (Maslov-Sneppen) che conserva il grado di ogni nodo e la
  distribuzione dei pesi; poi (opzionale) i pesi sono riassegnati agli archi nuovi nello stesso ordine di rango della
  distanza che avevano, per mantenere la relazione peso-distanza "per quanto possibile". La forza (somma dei pesi)
  per nodo NON e' conservata esattamente: `strength_correlation` la misura.
- `geometric_connectome`: W_ij = exp(-d_ij / lambda) (nessuna tractografia, solo distanza).
Null di ritardi:
- `shuffled_delays`: permuta le distanze tra le coppie (stesso insieme di valori, mappa spaziale distrutta).
- `uniform_delays`: tutte le distanze = media (stesso ritardo medio, nessuna struttura).
- `no_delays`: distanze zero (usare FitSpec.delay_scale=0 e' equivalente).
Null per il gradiente:
- `permuted_gradient`: permutazione casuale di h (distrugge anche l'autocorrelazione spaziale: null debole).
- `spin_gradients`: rotazioni casuali della sfera (Alexander-Bloch 2018) con riassegnazione al centroide piu' vicino:
  preserva l'autocorrelazione spaziale. Richiede coordinate dei centroidi SULLA SFERA (non sulla white).
- `posterior_anterior_map`: la mappa concorrente (coordinata y dei centroidi, standardizzata).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation


def _edges(C):
    iu = np.triu_indices_from(C, 1)
    m = C[iu] > 0
    return iu[0][m], iu[1][m], C[iu][m]


def shuffled_connectome(C: np.ndarray, D: np.ndarray | None = None, seed: int = 69, n_swap_factor: float = 10.0,
                        keep_weight_distance: bool = True) -> np.ndarray:
    """Connettoma rimescolato (simmetrico, diagonale 0). Vedi docstring del modulo."""
    rng = np.random.default_rng(seed)
    n = C.shape[0]
    a, b, w = _edges(C)
    A = np.zeros((n, n), dtype=bool)
    A[a, b] = A[b, a] = True
    ea, eb = a.copy(), b.copy()
    n_edges = ea.size
    n_swaps = int(n_swap_factor * n_edges)
    for _ in range(n_swaps):
        i, j = rng.integers(0, n_edges, 2)
        if i == j:
            continue
        p, q = ea[i], eb[i]
        r, s = ea[j], eb[j]
        if rng.random() < 0.5:           # orientazione casuale dell'arco j
            r, s = s, r
        # scambio (p,q),(r,s) -> (p,s),(r,q): serve che i 4 nodi siano distinti e i nuovi archi non esistano
        if len({p, q, r, s}) < 4 or A[p, s] or A[r, q]:
            continue
        A[p, q] = A[q, p] = A[r, s] = A[s, r] = False
        A[p, s] = A[s, p] = A[r, q] = A[q, r] = True
        ea[i], eb[i] = p, s
        ea[j], eb[j] = r, q
    new_a, new_b = np.where(np.triu(A, 1))
    # assegnazione dei pesi
    if keep_weight_distance and D is not None:
        d_new = D[new_a, new_b]
        d_old = D[a, b]
        # i pesi, ordinati per distanza originale, vanno agli archi nuovi ordinati per distanza (stesso rango)
        w_sorted = w[np.argsort(d_old, kind="stable")]
        w_new = np.empty_like(w)
        w_new[np.argsort(d_new, kind="stable")] = w_sorted
    else:
        w_new = rng.permutation(w)
    out = np.zeros_like(C, dtype=float)
    out[new_a, new_b] = w_new
    return out + out.T


def strength_correlation(C1: np.ndarray, C2: np.ndarray) -> float:
    """Correlazione tra le forze dei nodi (somma dei pesi) di due connettomi: quanto il null conserva la forza."""
    return float(np.corrcoef(C1.sum(1), C2.sum(1))[0, 1])


def geometric_connectome(D: np.ndarray, lam: float, density: float | None = None) -> np.ndarray:
    """W_ij = exp(-D_ij / lam), diagonale 0. Con `density` (0-1) si tengono solo gli archi piu' forti, per avere la
    stessa sparsita' del connettoma vero (altrimenti e' denso: scelta da dichiarare)."""
    W = np.exp(-np.asarray(D, float) / lam)
    np.fill_diagonal(W, 0.0)
    if density is not None:
        iu = np.triu_indices_from(W, 1)
        k = int(round(density * iu[0].size))
        thr = np.sort(W[iu])[::-1][k - 1]
        W = np.where(W >= thr, W, 0.0)
        W = np.triu(W, 1)
        W = W + W.T
    return W


def geometric_connectome_matched(C: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Null geometrico "alla stessa scala": STESSO numero di archi e STESSI valori dei pesi del connettoma vero
    (quindi stessa distribuzione compressa, stessa sparsita'), ma assegnati agli archi solo in base alla distanza: i pesi piu'
    grandi vanno alle coppie piu' vicine (rango). Toglie la tractografia, tiene la geometria, e confronta alla pari
    (a differenza di exp(-d/lambda), i cui pesi hanno un'altra scala). Complementare a `geometric_connectome`."""
    iu = np.triu_indices_from(C, 1)
    w = np.sort(C[iu][C[iu] > 0])[::-1]                       # pesi veri, dal piu' forte
    k = w.size
    d = D[iu]
    order = np.argsort(d, kind="stable")[:k]                  # le k coppie piu' vicine
    out = np.zeros_like(C, dtype=float)
    out[iu[0][order], iu[1][order]] = w
    return out + out.T


def estimate_lambda(C: np.ndarray, D: np.ndarray) -> float:
    """lambda del miglior decadimento esponenziale dei pesi PRESENTI con la distanza: regressione di log(w) su d.
    ATTENZIONE: i pesi ENIGMA sono gia' log-trasformati (base non dichiarata): questa e' solo una stima indicativa."""
    a, b, w = _edges(C)
    d = D[a, b]
    slope = np.polyfit(d, np.log(w), 1)[0]
    if slope >= 0:
        raise ValueError("i pesi non decadono con la distanza: lambda non definito")
    return float(-1.0 / slope)


def shuffled_delays(D: np.ndarray, seed: int = 69) -> np.ndarray:
    """Permuta le distanze (e quindi i ritardi) tra le coppie (i<j), mantenendo simmetria e diagonale 0."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices_from(D, 1)
    out = np.zeros_like(D, dtype=float)
    out[iu] = rng.permutation(D[iu])
    return out + out.T


def uniform_delays(D: np.ndarray) -> np.ndarray:
    iu = np.triu_indices_from(D, 1)
    out = np.zeros_like(D, dtype=float)
    out[iu] = D[iu].mean()
    return out + out.T


def no_delays(D: np.ndarray) -> np.ndarray:
    return np.zeros_like(D, dtype=float)


def permuted_gradient(h: np.ndarray, n: int, seed: int = 69) -> np.ndarray:
    """(n, regioni) permutazioni casuali di h."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(h) for _ in range(n)])


def spin_gradients(h: np.ndarray, sphere_xyz: np.ndarray, n: int, seed: int = 69) -> np.ndarray:
    """(n, regioni) mappe h ruotate sulla sfera (spin test di Alexander-Bloch et al. 2018, assegnazione al centroide
    piu' vicino con riassegnazione unica via Hungarian). `sphere_xyz` (regioni, 3) = centroidi sulla superficie sferica."""
    rng = np.random.default_rng(seed)
    P = sphere_xyz / np.linalg.norm(sphere_xyz, axis=1, keepdims=True)
    out = np.empty((n, h.size))
    for k in range(n):
        R = Rotation.random(random_state=rng.integers(0, 2 ** 31 - 1)).as_matrix()
        cost = np.linalg.norm(P[:, None, :] - (P @ R.T)[None, :, :], axis=2)     # i: regione di arrivo, j: regione ruotata
        row, col = linear_sum_assignment(cost)
        perm = np.empty(h.size, dtype=int)
        perm[row] = col
        out[k] = h[perm]
    return out


def posterior_anterior_map(centroids: np.ndarray) -> np.ndarray:
    """Mappa concorrente: coordinata y (posteriore -> anteriore) dei centroidi, standardizzata."""
    y = centroids[:, 1]
    return (y - y.mean()) / y.std()


def gradient_null_pvalue(stat_true: float, stat_null: np.ndarray, alternative: str = "greater") -> float:
    """p-value empirico con correzione (k+1)/(n+1)."""
    stat_null = np.asarray(stat_null)
    k = (stat_null >= stat_true).sum() if alternative == "greater" else (stat_null <= stat_true).sum()
    return float((k + 1) / (stat_null.size + 1))
