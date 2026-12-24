"""Rete whole-brain: N nodi (WC o JR) accoppiati dal connettoma con ritardi.

Categoria: DINAMICA + ANATOMIA. L'osservazione EEG (leadfield, guadagno, fondo) sta in `observation.py`.

Accoppiamento (uguale per i due modelli, cambia solo cosa viaggia e dove entra):
    inp_i(t) = G * sum_j Cn_ij * out_j(t - tau_ij),   tau_ij = D_ij / v
    WC: out = E_j,                 inp_i si somma al drive P dentro la sigmoide di E_i
    JR: out = S(y1_j - y2_j),      inp_i si somma al drive p (equazione di y4, moltiplicato per A*a)
Cn = connettoma normalizzato (`anatomy.normalize_connectome`), G = forza globale.
ATTENZIONE: G non e' confrontabile tra WC e JR (unita' diverse: la scarica JR vale al massimo 2*e0 = 5/s,
E di WC e' in [0, 1]). Si confrontano ruoli (accoppiamento effettivo, smorzamento), non valori grezzi (brief 5.3).

Eterogeneita': `time_scale` puo' essere un array (n,) (gradiente tau_i = tau_0 * exp(gamma * h_i)).
Il punto fisso NON dipende da time_scale. Il punto fisso della rete (con accoppiamento) si trova con
continuazione in G (0 -> G) e Newton, partendo dal punto fisso del nodo isolato.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root

from .nodes import JansenRit, WilsonCowan, with_params

MODELS = ("wc", "jr")


def make_node(model: str, drive: float, time_scale=1.0, sigma: float = 1.0, **kw):
    """Nodo (scalare o con time_scale vettoriale) con drive e rumore dati. `kw` sovrascrive parametri interni."""
    if model == "wc":
        return WilsonCowan(P=drive, time_scale=time_scale, sigma=sigma, **kw)
    if model == "jr":
        return JansenRit(p=drive, time_scale=time_scale, sigma=sigma, **kw)
    raise ValueError(f"modello sconosciuto: {model!r} (attesi {MODELS})")


def select_fixed_point(node, branch: str = "lowest") -> tuple[np.ndarray, bool]:
    """Sceglie un punto fisso del nodo isolato. Ritorna (y*, stabile).

    Preferisce i punti fisso stabili; tra questi 'lowest' prende quello con la prima variabile piu' bassa
    (stato di bassa attivita', raggiungibile dal silenzio), 'highest' quello piu' alto. Se nessuno e' stabile
    ritorna quello con parte reale massima piu' piccola e stable=False."""
    fps = node.fixed_points()
    if not fps:
        raise RuntimeError("nessun punto fisso trovato")
    info = [(fp, node.modes(fp)) for fp in fps]
    stable = [(fp, m) for fp, m in info if m.stable]
    if stable:
        stable.sort(key=lambda t: t[0][0], reverse=(branch == "highest"))
        return stable[0][0], True
    best = min(info, key=lambda t: t[1].max_real)
    return best[0], False


@dataclass
class Network:
    """Rete accoppiata. Tutti i campi sono parametri espliciti (nessun valore nascosto)."""
    model: str
    Cn: np.ndarray                    # (n, n) connettoma NORMALIZZATO, simmetrico, diagonale 0
    D: np.ndarray                     # (n, n) distanze (mm)
    v: float                          # velocita' di conduzione (m/s)
    G: float                          # forza globale dell'accoppiamento (unita' della scala di Cn)
    drive: float                      # drive del nodo isolato (P per WC, p per JR)
    time_scale: float | np.ndarray = 1.0   # scalare o (n,)
    sigma: float = 1.0                # ampiezza del rumore dinamico (1 nel regime lineare: il guadagno lo assorbe)
    node_kw: dict = field(default_factory=dict)
    branch: str = "lowest"
    delay_scale: float = 1.0          # moltiplicatore dei ritardi (diagnostica 0.5-1.5); 0 = nessun ritardo

    def __post_init__(self):
        self.Cn = np.asarray(self.Cn, float)
        self.D = np.asarray(self.D, float)
        n = self.Cn.shape[0]
        if self.Cn.shape != (n, n) or self.D.shape != (n, n):
            raise ValueError("Cn e D devono essere (n, n)")
        if self.model not in MODELS:
            raise ValueError(f"modello sconosciuto: {self.model!r}")
        ts = np.asarray(self.time_scale, float)
        if ts.ndim == 1 and ts.shape[0] != n:
            raise ValueError("time_scale vettoriale deve avere lunghezza n")
        self._fp = None

    # ---------------------------------------------------------------- proprieta'
    @property
    def n(self) -> int:
        return self.Cn.shape[0]

    @property
    def delays(self) -> np.ndarray:
        """tau_ij in secondi = D(mm)*1e-3 / v(m/s), moltiplicato per delay_scale."""
        return self.delay_scale * self.D * 1e-3 / self.v

    @property
    def node(self):
        """Nodo vettorializzato: ogni parametro scalare (drive, k) vale per tutte le regioni, k puo' essere (n,)."""
        return make_node(self.model, self.drive, self.time_scale, self.sigma, **self.node_kw)

    @property
    def n_state(self) -> int:
        return self.node.n_state

    def _node_scalar(self):
        return make_node(self.model, self.drive, 1.0, self.sigma, **self.node_kw)

    # ---------------------------------------------------------------- punto fisso
    def fixed_point(self) -> tuple[np.ndarray, bool]:
        """Punto fisso della rete (n, n_state) e se il nodo isolato di partenza era stabile.

        Newton (scipy `root`, jacobiana analitica a blocchi) partendo dal punto fisso del nodo isolato. Si prova prima
        in un solo passo (veloce); se non converge si usa la continuazione G_s = s*G, s: 0 -> 1, con 4 poi 16 passi.
        All'equilibrio i ritardi non contano (le uscite sono costanti)."""
        if self._fp is not None:
            return self._fp
        last = None
        for n_steps in (1, 4, 16):
            try:
                self._fp = self._solve_fixed_point(n_steps)
                return self._fp
            except RuntimeError as e:
                last = e
        raise last

    def _solve_fixed_point(self, n_steps: int) -> tuple[np.ndarray, bool]:
        y1, ok = select_fixed_point(self._node_scalar(), self.branch)
        n, ns = self.n, y1.size
        node1 = make_node(self.model, self.drive, 1.0, self.sigma, **self.node_kw)   # time_scale=1: stessa soluzione, miglior condizionamento
        y = np.tile(y1, (n, 1))
        for s in np.linspace(0.0, 1.0, n_steps + 1)[1:] if self.G != 0 else []:
            Gs = s * self.G

            def fun(x):
                yy = x.reshape(n, ns)
                inp = Gs * (self.Cn @ node1.coupling_output(yy))
                return node1.drift(yy, inp).ravel()

            def jac(x):
                yy = x.reshape(n, ns)
                inp = Gs * (self.Cn @ node1.coupling_output(yy))
                Jb, b, c = linearize_blocks(node1, yy, inp)
                J4 = Gs * np.einsum("ia,ij,jb->iajb", b, self.Cn, c)      # d drift_i / d y_j = Gs * b_i * Cn_ij * c_j^T
                idx = np.arange(n)
                J4[idx, :, idx, :] += Jb
                return J4.reshape(n * ns, n * ns)

            sol = root(fun, y.ravel(), jac=jac, method="hybr", tol=1e-12)
            if not sol.success and np.abs(fun(sol.x)).max() > 1e-6:
                raise RuntimeError(f"Newton non converge a G={Gs:.4g}: {sol.message}")
            y = sol.x.reshape(n, ns)
        self._fp = (y, ok)
        return self._fp


def linearize_blocks(node, y: np.ndarray, inp: np.ndarray):
    """Linearizzazione per regione, tutte insieme (differenze centrali, batch sulle regioni).

    Ritorna:
      Jb (n, ns, ns): Jacobiana di ogni nodo a input di rete fisso,
      b  (n, ns):     d drift / d inp  (dove entra l'accoppiamento),
      c  (n, ns):     d coupling_output / d y  (cosa viaggia verso gli altri)."""
    n, ns = y.shape
    Jb = np.empty((n, ns, ns))
    for j in range(ns):
        h = 1e-6 * (1.0 + np.abs(y[:, j]))
        yp, ym = y.copy(), y.copy()
        yp[:, j] += h
        ym[:, j] -= h
        Jb[:, :, j] = (node.drift(yp, inp) - node.drift(ym, inp)) / (2 * h[:, None])
    hi = 1e-6 * (1.0 + np.abs(inp))
    b = (node.drift(y, inp + hi) - node.drift(y, inp - hi)) / (2 * hi[:, None])
    c = np.empty((n, ns))
    for j in range(ns):
        h = 1e-6 * (1.0 + np.abs(y[:, j]))
        yp, ym = y.copy(), y.copy()
        yp[:, j] += h
        ym[:, j] -= h
        c[:, j] = (node.coupling_output(yp) - node.coupling_output(ym)) / (2 * h)
    return Jb, b, c


def full_jacobian(net: Network, y: np.ndarray, K: np.ndarray | None = None) -> np.ndarray:
    """Jacobiana piena (n*ns, n*ns) della rete linearizzata. K (n,n) e' la matrice di accoppiamento effettiva:
    default `Cn` (ritardo nullo, cioe' ω→0); a frequenza ω si passa `Cn * exp(-i ω tau)` (complessa).
    Solo per verifiche e diagnostica: gli spettri usano la formula a basso rango in `linear_spectra.py`."""
    n, ns = y.shape
    node = net.node
    inp = net.G * (net.Cn @ node.coupling_output(y))
    Jb, b, c = linearize_blocks(node, y, inp)
    K = net.Cn if K is None else K
    J4 = net.G * np.einsum("ia,ij,jb->iajb", b, K, c)
    idx = np.arange(n)
    J4[idx, :, idx, :] += Jb
    return J4.reshape(n * ns, n * ns)


def zero_delay_modes(net: Network, y: np.ndarray | None = None) -> dict:
    """Autovalori della rete a RITARDO NULLO (proxy di stabilita': i ritardi possono destabilizzare, vedi diagnostics).

    Ritorna max_real (>0 instabile), frequenza e smorzamento relativo -Re/|Im| del modo oscillante piu' vicino
    all'asse immaginario."""
    if y is None:
        y, _ = net.fixed_point()
    lam = np.linalg.eigvals(full_jacobian(net, y))
    osc = lam[lam.imag > 1e-9]
    mr = float(lam.real.max())
    if osc.size == 0:
        return dict(max_real=mr, freq_hz=0.0, damping=np.inf, stable=mr < 0)
    d = osc[np.argmax(osc.real)]
    return dict(max_real=mr, freq_hz=float(d.imag / (2 * np.pi)), damping=float(-d.real / d.imag), stable=mr < 0)


def gradient_time_scale(k0: float, gamma: float, h: np.ndarray) -> np.ndarray:
    """k_i = k0 * exp(-gamma * z_i), con z = h standardizzato (media 0, sd 1). Equivale a tau_i = tau_0 * exp(gamma*z_i)
    (brief sez. 11: tempi piu' lunghi dove h e' alto = associativo, se gamma > 0). gamma = 0 -> baseline omogenea."""
    h = np.asarray(h, float)
    z = (h - h.mean()) / h.std()
    return k0 * np.exp(-gamma * z)
