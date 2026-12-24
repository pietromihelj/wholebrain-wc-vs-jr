"""Cross-spettro analitico della rete linearizzata attorno al punto fisso (brief, sez. 10).

Modello: dy = (J_blk y + G * B K(w) C^T y) dt + N dW   con
  J_blk  Jacobiane dei nodi (blocchi), B (n*ns x n) dove entra l'accoppiamento, C^T (n x n*ns) cosa viaggia,
  K_ij(w) = Cn_ij * exp(-i w tau_ij) (ritardi come fattori di fase), N = vettori di rumore dei nodi.
Variabile osservata x_i = r_i . y_i. Funzione di trasferimento dal rumore dei nodi a x:

  Hx(w) = diag(h) + diag(rho) (I - G K diag(gamma))^-1 G K diag(kappa)

con gli scalari per nodo (D_i = i w I - J_i):
  h = r^T D^-1 m,  rho = r^T D^-1 b,  gamma = c^T D^-1 b,  kappa = c^T D^-1 m.
E' la formula di Woodbury: tutto si riduce a risolvere sistemi (n x n) invece di (n*ns x n*ns) -> veloce
(il fit chiama questa funzione migliaia di volte). La stessa quantita' calcolata con la Jacobiana piena e'
`hx_bruteforce` (usata nei test per verificare l'uguaglianza).

Cross-spettro unilaterale delle variabili regionali: S_x(f) = 2 * Hx Hx^H (rumore indipendente tra regioni,
ampiezza sigma, gia' contenuta nel vettore m del nodo). Convenzione identica a `nodes._Node.linear_psd`.
Il cross-spettro ai sensori (leadfield, guadagno, fondo) si costruisce in `observation.py`.

Validita': solo se il punto fisso e' stabile (anche con ritardi: il controllo con ritardi e' in diagnostics).
"""
from __future__ import annotations

import numpy as np

from .network import Network, full_jacobian, linearize_blocks


def _node_scalars(net: Network, y: np.ndarray, freqs: np.ndarray):
    """h, rho, gamma, kappa con shape (nf, n).

    Per velocita' (serve migliaia di volte nel fit) si diagonalizza una volta ogni blocco J_i = V diag(lam) V^-1:
        r^T (iw - J)^-1 m = sum_k (r.V_k)(V^-1 m)_k / (iw - lam_k)
    Se un blocco e' quasi difettivo (V mal condizionata) si ricade sulla soluzione diretta dei sistemi lineari."""
    node = net.node
    n, ns = y.shape
    inp = net.G * (net.Cn @ node.coupling_output(y))
    Jb, b, c = linearize_blocks(node, y, inp)
    m = np.broadcast_to(node.noise_vector(), (n, ns))             # vettore di rumore per regione (sigma incluso)
    r = np.broadcast_to(node.readout, (n, ns))
    w = 2 * np.pi * np.asarray(freqs, float)
    lam, V = np.linalg.eig(Jb)                                     # (n, ns), (n, ns, ns)
    if np.linalg.cond(V).max() > 1e8:
        return _node_scalars_direct(Jb, b, c, m, r, w)
    Vinv_m = np.linalg.solve(V, m[..., None].astype(complex))[..., 0]       # (n, ns)
    Vinv_b = np.linalg.solve(V, b[..., None].astype(complex))[..., 0]
    rV = np.einsum("ia,iak->ik", r, V)
    cV = np.einsum("ia,iak->ik", c, V)
    den = 1.0 / (1j * w[:, None, None] - lam[None])                # (nf, n, ns)
    h = np.einsum("ik,ik,fik->fi", rV, Vinv_m, den)
    rho = np.einsum("ik,ik,fik->fi", rV, Vinv_b, den)
    gamma = np.einsum("ik,ik,fik->fi", cV, Vinv_b, den)
    kappa = np.einsum("ik,ik,fik->fi", cV, Vinv_m, den)
    return h, rho, gamma, kappa


def _node_scalars_direct(Jb, b, c, m, r, w):
    n, ns = m.shape
    Dm = 1j * w[:, None, None, None] * np.eye(ns) - Jb[None]
    rhs = np.stack([m, b], axis=-1)
    sol = np.linalg.solve(Dm, np.broadcast_to(rhs, (len(w), n, ns, 2)))
    Dim, Dib = sol[..., 0], sol[..., 1]
    return (np.einsum("ia,fia->fi", r, Dim), np.einsum("ia,fia->fi", r, Dib),
            np.einsum("ia,fia->fi", c, Dib), np.einsum("ia,fia->fi", c, Dim))


def transfer_matrix(net: Network, freqs, y: np.ndarray | None = None) -> np.ndarray:
    """Hx(f): (nf, n, n), dal rumore (n regioni) alle variabili osservate (n regioni). Formula a basso rango."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if y is None:
        y, _ = net.fixed_point()
    n = net.n
    h, rho, gamma, kappa = _node_scalars(net, y, freqs)
    w = 2 * np.pi * freqs
    K = net.Cn[None] * np.exp(-1j * w[:, None, None] * net.delays[None])      # (nf, n, n)
    GK = net.G * K
    M = np.eye(n)[None] - GK * gamma[:, None, :]                              # I - G K diag(gamma)
    rhs = GK * kappa[:, None, :]                                              # G K diag(kappa)
    X = np.linalg.solve(M, rhs)
    Hx = rho[:, :, None] * X
    idx = np.arange(n)
    Hx[:, idx, idx] += h
    return Hx


def regional_cross_spectrum(net: Network, freqs, y: np.ndarray | None = None) -> np.ndarray:
    """S_x(f) = 2 Hx Hx^H, (nf, n, n), unilaterale, unita' (variabile osservata)^2/Hz."""
    Hx = transfer_matrix(net, freqs, y)
    return 2.0 * Hx @ np.conj(np.swapaxes(Hx, 1, 2))


def hx_bruteforce(net: Network, freqs, y: np.ndarray | None = None) -> np.ndarray:
    """Stessa Hx(f) ma invertendo la matrice piena (n*ns x n*ns): lenta, solo per test."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if y is None:
        y, _ = net.fixed_point()
    n, ns = y.shape
    node = net.node
    m = np.broadcast_to(node.noise_vector(), (n, ns))
    r = np.broadcast_to(node.readout, (n, ns))
    N = np.zeros((n * ns, n))
    R = np.zeros((n, n * ns))
    for i in range(n):
        N[i * ns:(i + 1) * ns, i] = m[i]
        R[i, i * ns:(i + 1) * ns] = r[i]
    out = np.empty((len(freqs), n, n), complex)
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        K = net.Cn * np.exp(-1j * w * net.delays)
        A = 1j * w * np.eye(n * ns) - full_jacobian(net, y, K)
        out[k] = R @ np.linalg.solve(A, N)
    return out


def regional_log_psd_summary(net: Network, freqs, y=None) -> dict:
    """Riassunto rapido: frequenza del picco della PSD media sulle regioni."""
    S = regional_cross_spectrum(net, freqs, y)
    p = np.real(np.einsum("fii->fi", S)).mean(axis=1)
    return dict(peak_hz=float(np.asarray(freqs)[np.argmax(p)]), psd_mean=p)
