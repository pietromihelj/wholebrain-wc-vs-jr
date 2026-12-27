"""Nodi dinamici SINGOLI: Wilson-Cowan (WC) e Jansen-Rit (JR), con linearizzazione e simulazione.

Tre categorie da non confondere (brief, sez. 4): qui c'e' SOLO la dinamica di un nodo isolato.
Anatomia (src/anatomy.py) e osservazione EEG (leadfield, rumore di misura) stanno altrove.

Convenzioni (valide per entrambi i modelli)
- Tempo in secondi. `time_scale` k > 0 e' la scala temporale libera: l'intera deriva viene moltiplicata
  per k (dy/dt = k * F(y)), cioe' tutti i tempi del nodo si dividono per k. Le frequenze scalano con k, lo
  smorzamento relativo -Re(l)/|Im(l)| NON cambia, il punto fisso NON cambia.
- Rumore additivo bianco gaussiano, di ampiezza `sigma` (unita' / sqrt(s)), indipendente da k:
    WC: entra nell'equazione di E (variabile osservata E);
    JR: entra nell'input medio p (equazione di y4), moltiplicato per A*a come p stesso.
- Variabile osservata (primaria): WC -> E; JR -> y1 - y2 (potenziale netto sulla piramidale). Sensibilita'
  su altre scelte (E-I, input sinaptico) da fare dopo, perche' non sono equivalenti (brief, 5.1).
- Ogni modello espone: drift(y), noise_vector(), readout, fixed_points(), jacobian(y), modes(),
  linear_psd(f) e simulate().
- Nessun valore e' "appreso" qui: sono parametri standard, dichiarati nelle dataclass.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq


# ----------------------------------------------------------------------------------------------
# utilita' comuni
# ----------------------------------------------------------------------------------------------
def _roots_1d(f, lo: float, hi: float, n: int = 600) -> list[float]:
    """Tutte le radici di f(x) = 0 in [lo, hi] (scansione su griglia + brentq sui cambi di segno)."""
    x = np.linspace(lo, hi, n)
    v = np.array([f(xi) for xi in x])
    roots = []
    for i in range(n - 1):
        if v[i] == 0.0:
            roots.append(float(x[i]))
        elif v[i] * v[i + 1] < 0:
            roots.append(brentq(f, x[i], x[i + 1], xtol=1e-14, rtol=1e-13))
    if v[-1] == 0.0:
        roots.append(float(x[-1]))
    return roots


def numerical_jacobian(drift, y0: np.ndarray) -> np.ndarray:
    """Jacobiana per differenze centrali (la deriva e' liscia)."""
    y0 = np.asarray(y0, float)
    n = y0.size
    J = np.zeros((n, n))
    for j in range(n):
        h = 1e-6 * (1.0 + abs(y0[j]))
        e = np.zeros(n)
        e[j] = h
        J[:, j] = (drift(y0 + e) - drift(y0 - e)) / (2 * h)
    return J


@dataclass(frozen=True)
class Modes:
    """Sintesi lineare attorno a un punto fisso."""
    eigenvalues: np.ndarray
    max_real: float          # > 0: instabile
    freq_hz: float           # frequenza del modo oscillante dominante (0 se non ce ne sono)
    damping: float           # -Re/|Im| del modo dominante: grande = molto stabile, ~0 = vicino a Hopf, <0 = oltre Hopf
    stable: bool


class _Node:
    """Metodi condivisi; le sottoclassi definiscono drift, noise_vector, readout, fixed_points."""
    n_state = 0

    def jacobian(self, y: np.ndarray) -> np.ndarray:
        return numerical_jacobian(self.drift, y)

    def modes(self, y: np.ndarray) -> Modes:
        lam = np.linalg.eigvals(self.jacobian(y))
        osc = lam[lam.imag > 1e-9]                       # una sola per coppia coniugata
        mr = float(lam.real.max())
        if osc.size == 0:
            return Modes(lam, mr, 0.0, np.inf, mr < 0)
        d = osc[np.argmax(osc.real)]                      # modo oscillante piu' vicino all'asse immaginario
        return Modes(lam, mr, float(d.imag / (2 * np.pi)), float(-d.real / d.imag), mr < 0)

    def linear_psd(self, f: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """PSD unilaterale (unita'^2/Hz) della variabile osservata nel regime lineare:
        S(f) = 2 sigma^2 |c (i 2 pi f I - J)^-1 b|^2, con c = readout, b = noise_vector (senza sigma)."""
        if y is None:
            y = self.fixed_points()[0]
        J = self.jacobian(y)
        b = self.noise_vector() / (self.sigma if self.sigma else 1.0)
        c = self.readout
        out = np.empty(len(f))
        for i, fi in enumerate(np.asarray(f, float)):
            h = c @ np.linalg.solve(1j * 2 * np.pi * fi * np.eye(self.n_state) - J, b)
            out[i] = 2.0 * abs(h) ** 2
        return out * (self.sigma ** 2)

    def simulate(self, y0, T: float, dt: float = 2e-4, n_runs: int = 1, noise: bool = True,
                 decim: int = 5, burn: float = 2.0, seed: int = 69):
        """Integra (Heun stocastico con rumore additivo; RK4 senza). Ritorna (t, y) con y shape (n_runs, n_stato, n_t),
        sottocampionato di `decim` e senza i primi `burn` secondi."""
        rng = np.random.default_rng(seed)
        y0 = np.asarray(y0, float)
        y = np.tile(y0, (n_runs, 1)) if y0.ndim == 1 else y0.copy()   # y0 2D: una corsa per riga (anche parametri-array)
        n_runs = y.shape[0]
        n_steps = int(round(T / dt))
        n_burn = int(round(burn / dt))
        n_out = (n_steps - n_burn) // decim
        out = np.empty((n_runs, self.n_state, n_out))
        nv = self.noise_vector()
        sq = np.sqrt(dt)
        k = 0
        for s in range(n_steps):
            if noise:
                # Heun stocastico (rumore additivo): predittore + correttore con lo stesso incremento di rumore.
                # Euler-Maruyama aggiunge uno smorzamento NEGATIVO ~ omega^2 dt / 2 che destabilizza i modi poco smorzati.
                dW = nv * sq * rng.standard_normal((n_runs, 1))
                f0 = self.drift(y)
                yp = y + f0 * dt + dW
                y = y + 0.5 * (f0 + self.drift(yp)) * dt + dW
            else:
                k1 = self.drift(y)
                k2 = self.drift(y + 0.5 * dt * k1)
                k3 = self.drift(y + 0.5 * dt * k2)
                k4 = self.drift(y + dt * k3)
                y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            if s >= n_burn and (s - n_burn) % decim == 0 and k < n_out:
                out[:, :, k] = y
                k += 1
        t = (np.arange(n_out) * decim + n_burn) * dt
        return t, out


# ----------------------------------------------------------------------------------------------
# Wilson-Cowan
# ----------------------------------------------------------------------------------------------
def wc_sigmoid(x, a, th):
    """Sigmoide di Wilson-Cowan con offset sottratto: S(0) = 0."""
    return 1.0 / (1.0 + np.exp(-a * (x - th))) - 1.0 / (1.0 + np.exp(a * th))


@dataclass(frozen=True)
class WilsonCowan(_Node):
    """tau_E dE/dt = -E + S(c_ee E - c_ei I + P) + rumore ;  tau_I dI/dt = -I + S(c_ie E - c_ii I + Q).

    Parametri: quelli a ciclo limite di Wilson-Cowan (1972) come riportati in letteratura
    (c_ei=12, c_ie=15, c_ii=3; a_E=1.3, theta_E=4; a_I=2, theta_I=3.7; Q=0; tau_E=tau_I), TRANNE c_ee = 12
    invece di 16. Motivo (verificato con le scansioni): con c_ee = 16 il nodo passa da punto fisso a ciclo
    limite senza mai avere un fuoco stabile vicino a Hopf, quindi non esisterebbe un regime di risonanza
    rumorosa; con c_ee = 12 si ha un fuoco stabile poco smorzato per P ~ 1.5-5 e una Hopf a P ~ 5.
    Provenienza dei valori di Wilson-Cowan non verificata sul testo originale. tau_E = tau_I = 10 ms a
    time_scale = 1 (rapporto tau_I/tau_E = 1 fissato). Drive libero: P (Q fisso a 0).
    """
    c_ee: float = 12.0
    c_ei: float = 12.0
    c_ie: float = 15.0
    c_ii: float = 3.0
    a_e: float = 1.3
    th_e: float = 4.0
    a_i: float = 2.0
    th_i: float = 3.7
    tau_e: float = 0.010
    tau_i: float = 0.010
    P: float = 1.25
    Q: float = 0.0
    sigma: float = 0.0
    time_scale: float = 1.0
    observe: str = "E"            # variabile EEG: "E" oppure "E-I" (non equivalenti, brief 5.1: sensibilita' su entrambe)
    n_state = 2

    @property
    def readout(self) -> np.ndarray:
        if self.observe == "E":
            return np.array([1.0, 0.0])
        if self.observe == "E-I":
            return np.array([1.0, -1.0])
        raise ValueError(f"observe sconosciuto: {self.observe!r} (atteso 'E' o 'E-I')")

    def noise_vector(self) -> np.ndarray:
        return np.array([self.sigma, 0.0])

    def coupling_output(self, y):
        """Quantita' che il nodo INVIA agli altri (accoppiamento): WC -> E."""
        return y[..., 0]

    def drift(self, y, inp=0.0):
        """`inp` = input di rete (G * somma pesata delle uscite ritardate dei vicini), sommato al drive P dentro la sigmoide di E."""
        E, I = y[..., 0], y[..., 1]
        dE = self.time_scale / self.tau_e * (-E + wc_sigmoid(self.c_ee * E - self.c_ei * I + self.P + inp, self.a_e, self.th_e))
        dI = self.time_scale / self.tau_i * (-I + wc_sigmoid(self.c_ie * E - self.c_ii * I + self.Q, self.a_i, self.th_i))
        return np.stack([dE, dI], axis=-1)

    def fixed_points(self) -> list[np.ndarray]:
        """Tutti i punti fisso (la deriva non dipende da time_scale). I da E e' unica (g monotona), poi si cercano le radici in E."""
        lo = wc_sigmoid(-50.0, 1.0, 0.0) - 1e-9
        s_max = 1.0 - 1.0 / (1.0 + np.exp(max(self.a_e * self.th_e, self.a_i * self.th_i)))

        def I_of_E(E):
            g = lambda I: I - wc_sigmoid(self.c_ie * E - self.c_ii * I + self.Q, self.a_i, self.th_i)
            return brentq(g, -0.1, 1.1, xtol=1e-14)

        def h(E):
            return E - wc_sigmoid(self.c_ee * E - self.c_ei * I_of_E(E) + self.P, self.a_e, self.th_e)

        return [np.array([E, I_of_E(E)]) for E in _roots_1d(h, -0.05, 1.05, 500)]


# ----------------------------------------------------------------------------------------------
# Jansen-Rit
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class JansenRit(_Node):
    """Jansen & Rit (1995), formulazione a 6 variabili (y0..y5), tempo in secondi.

        y0' = y3                    y3' = A a S(y1 - y2)            - 2a y3 - a^2 y0
        y1' = y4                    y4' = A a (p + C2 S(C1 y0))     - 2a y4 - a^2 y1
        y2' = y5                    y5' = B b C4 S(C3 y0)           - 2b y5 - b^2 y2
        S(v) = 2 e0 / (1 + exp(r (v0 - v)))          osservata: y1 - y2

    Parametri standard (A=3.25 mV, B=22 mV, a=100/s, b=50/s, C=135, C1=C, C2=0.8C, C3=C4=0.25C,
    e0=2.5/s, v0=6 mV, r=0.56/mV). Drive libero: p (impulsi/s); p ~ 220 e' il valore alfa classico.
    time_scale k: equivale a moltiplicare a, b, A, B per k (rescaling esatto del tempo).
    Unita': y in mV, quindi la deriva ha mV/s. Qui le y sono in mV per coerenza con v0 e r.
    """
    A: float = 3.25
    B: float = 22.0
    a: float = 100.0
    b: float = 50.0
    C: float = 135.0
    e0: float = 2.5
    v0: float = 6.0
    r: float = 0.56
    p: float = 220.0
    sigma: float = 0.0          # rumore su p, in impulsi/s per sqrt(s)
    time_scale: float = 1.0
    n_state = 6

    @property
    def readout(self) -> np.ndarray:
        return np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0])     # y1 - y2

    def noise_vector(self) -> np.ndarray:
        v = np.zeros(6)
        v[4] = self.A * self.a * self.sigma
        return v

    def S(self, v):
        with np.errstate(over="ignore"):                  # exp enorme -> inf -> sigmoide 0, corretto
            return 2.0 * self.e0 / (1.0 + np.exp(self.r * (self.v0 - v)))

    @property
    def C1(self): return self.C

    @property
    def C2(self): return 0.8 * self.C

    @property
    def C3(self): return 0.25 * self.C

    @property
    def C4(self): return 0.25 * self.C

    def coupling_output(self, y):
        """Quantita' che il nodo INVIA agli altri: JR -> tasso di scarica piramidale S(y1 - y2) (impulsi/s)."""
        return self.S(y[..., 1] - y[..., 2])

    def drift(self, y, inp=0.0):
        """`inp` = input di rete (impulsi/s), sommato al drive p: entra nell'equazione di y4 come p stesso."""
        y0, y1, y2, y3, y4, y5 = (y[..., i] for i in range(6))
        k, A, B, a, b = self.time_scale, self.A, self.B, self.a, self.b
        d3 = A * a * self.S(y1 - y2) - 2 * a * y3 - a * a * y0
        d4 = A * a * (self.p + inp + self.C2 * self.S(self.C1 * y0)) - 2 * a * y4 - a * a * y1
        d5 = B * b * self.C4 * self.S(self.C3 * y0) - 2 * b * y5 - b * b * y2
        return np.asarray(k)[..., None] * np.stack([y3, y4, y5, d3, d4, d5], axis=-1)   # k scalare o per-regione (n,)

    def fixed_points(self) -> list[np.ndarray]:
        """Punti fisso: con y3=y4=y5=0 resta una sola equazione nell'incognita y0."""
        A, B, a, b = self.A, self.B, self.a, self.b

        def y12(y0):
            return (A / a) * (self.p + self.C2 * self.S(self.C1 * y0)), (B / b) * self.C4 * self.S(self.C3 * y0)

        def f(y0):
            y1, y2 = y12(y0)
            return y0 - (A / a) * self.S(y1 - y2)

        out = []
        for y0 in _roots_1d(f, 0.0, (A / a) * 2 * self.e0 * 1.01, 800):
            y1, y2 = y12(y0)
            out.append(np.array([y0, y1, y2, 0.0, 0.0, 0.0]))
        return out


def with_params(node, **kw):
    """Copia del nodo con parametri cambiati (le dataclass sono immutabili)."""
    return replace(node, **kw)
