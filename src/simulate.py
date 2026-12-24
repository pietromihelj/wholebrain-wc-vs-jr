"""Simulazione NON lineare della rete con ritardi (riferimento/controllo del ramo lineare, brief sez. 10).

Schema: Heun stocastico (rumore additivo; Euler-Maruyama destabilizza i modi poco smorzati, vedi nodes.py)
con buffer circolare della storia delle uscite. Ritardi in passi: d_ij = max(1, round(tau_ij / dt)); un ritardo
piu' piccolo di dt viene quindi arrotondato a dt (dichiarato). Con d >= 1 il passo di correzione di Heun usa
l'input esatto al tempo t+dt (dipende solo da uscite gia' note), quindi non c'e' approssimazione aggiuntiva.
Nessun loop sulle regioni: ogni passo e' vettorizzato su (n, n_stato).
"""
from __future__ import annotations

import numpy as np

from .network import Network


def simulate_network(net: Network, T: float, dt: float = 5e-4, burn: float = 2.0, decim: int = 2,
                     noise: bool = True, y0: np.ndarray | None = None, seed: int = 69):
    """Integra la rete. Ritorna dict con:
       t (n_t,), x (n, n_t) variabile osservata regionale, y (n, ns, n_t) stato completo (solo se `keep_state`
       e' richiesto con `simulate_network_state`), fs (Hz dopo decimazione).
    `y0` default = punto fisso della rete (cosi' il transitorio e' solo quello del rumore)."""
    out = simulate_network_state(net, T, dt, burn, decim, noise, y0, seed, keep_state=False)
    return out


def simulate_network_state(net: Network, T: float, dt: float = 5e-4, burn: float = 2.0, decim: int = 2,
                           noise: bool = True, y0: np.ndarray | None = None, seed: int = 69,
                           keep_state: bool = True):
    node = net.node
    n, ns = net.n, node.n_state
    if y0 is None:
        y0, _ = net.fixed_point()
    y = np.array(y0, float).copy()
    d = np.maximum(1, np.rint(net.delays / dt).astype(int))
    np.fill_diagonal(d, 1)
    H = int(d.max()) + 2
    hist = np.empty((n, H))
    hist[:] = node.coupling_output(y)[:, None]            # storia iniziale costante (punto fisso)
    cols = np.arange(n)[None, :]
    G, Cn = net.G, net.Cn
    nv = node.noise_vector()
    sq = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    readout = node.readout
    n_steps = int(round(T / dt))
    n_burn = int(round(burn / dt))
    n_out = (n_steps - n_burn) // decim
    x_out = np.empty((n, n_out))
    y_out = np.empty((n, ns, n_out)) if keep_state else None
    k = 0

    def net_input(t_idx):
        # uscite dei vicini al tempo (t_idx - d_ij): una gather (n, n)
        past = hist[cols, (t_idx - d) % H]
        return G * (Cn * past).sum(axis=1)

    for s in range(n_steps):
        hist[:, s % H] = node.coupling_output(y)           # uscita al tempo s (prima del passo)
        inp0 = net_input(s)
        f0 = node.drift(y, inp0)
        if noise:
            dW = nv[None, :] * sq * rng.standard_normal((n, 1))
            yp = y + f0 * dt + dW
            inp1 = net_input(s + 1)                        # usa solo uscite fino a s (d >= 1): esatto
            y = y + 0.5 * (f0 + node.drift(yp, inp1)) * dt + dW
        else:
            inp1 = net_input(s + 1)
            yp = y + f0 * dt
            y = y + 0.5 * (f0 + node.drift(yp, inp1)) * dt          # Heun deterministico (stesso schema)
        if s >= n_burn and (s - n_burn) % decim == 0 and k < n_out:
            x_out[:, k] = y @ readout
            if keep_state:
                y_out[:, :, k] = y
            k += 1
    if not np.all(np.isfinite(x_out)):
        raise FloatingPointError("la simulazione e' divergente (non finita): regime instabile o dt troppo grande")
    t = (np.arange(n_out) * decim + n_burn) * dt
    res = dict(t=t, x=x_out, fs=1.0 / (decim * dt))
    if keep_state:
        res["y"] = y_out
    return res
