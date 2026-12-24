"""Diagnostica: stabilita' CON ritardi (Nyquist), regime dinamico, origine del ritmo (brief sez. 5.3 e 9).

Stabilita' con ritardi. Il sistema linearizzato ha equazione caratteristica
    det(sI - J_blk - G B K(s) C^T) = det(sI - J_blk) * det(I - G K(s) diag(gamma(s)))     (lemma del determinante)
con gamma_i(s) = c_i^T (sI - J_i)^-1 b_i e K_ij(s) = Cn_ij exp(-s tau_ij). Se TUTTI i blocchi locali J_i sono
stabili, le radici instabili (Re s > 0) sono gli zeri di F(s) = det(I - G K(s) diag(gamma(s))) nel semipiano destro
(F non ha poli la'). F -> 1 per |s| -> inf. Principio dell'argomento lungo l'asse immaginario:
    Z = -(phi_end - phi_0) / pi,    phi = fase srotolata di F(i w), w da 0 a w_max, phi_0 = arg F(0) in {0, pi}
(si usa F(-i w) = conj F(i w)). Z = 0 <=> rete stabile, anche con ritardi. Se un blocco locale e' instabile la
funzione dichiara "instabile" (criterio conservativo: potrebbe essere stabilizzato dall'accoppiamento).
Valido per il punto fisso trovato; la verifica finale resta la simulazione non lineare (`simulate.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .linear_spectra import _node_scalars, regional_cross_spectrum
from .network import Network, linearize_blocks, zero_delay_modes


def local_blocks_stable(net: Network, y: np.ndarray) -> tuple[bool, float]:
    """Tutti i blocchi locali J_i (con input di rete fisso) sono stabili? Ritorna (ok, max Re autovalore)."""
    node = net.node
    inp = net.G * (net.Cn @ node.coupling_output(y))
    Jb, _, _ = linearize_blocks(node, y, inp)
    mr = float(np.linalg.eigvals(Jb).real.max())
    return mr < 0, mr


def _nyquist_phase(net: Network, y: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Fase (principale, in (-pi, pi]) di F(i w) = det(I - G K gamma) alle frequenze date."""
    n = net.n
    _, _, gamma, _ = _node_scalars(net, y, freqs)
    w = 2 * np.pi * freqs
    K = net.Cn[None] * np.exp(-1j * w[:, None, None] * net.delays[None])
    M = np.eye(n)[None] - net.G * K * gamma[:, None, :]
    sign, _ = np.linalg.slogdet(M)
    return np.angle(sign)


def _cutoff_frequency(net: Network, y: np.ndarray, f_max: float, bound: float = 0.5) -> float:
    """Frequenza oltre la quale ||G K diag(gamma)||_2 <= bound < 1 (bound conservativo: ||K||_2 <= ||Cn||_F, perche'
    |K_ij| = Cn_ij). Oltre, F non puo' avvolgersi attorno a 0 e la fase tende a 0: non serve campionare di piu'."""
    probe = np.geomspace(1.0, 20000.0, 300)
    _, _, gamma, _ = _node_scalars(net, y, probe)
    nb = net.G * np.linalg.norm(net.Cn) * np.abs(gamma).max(axis=1)
    above = np.where(nb >= bound)[0]
    f_cut = 20.0 if above.size == 0 else float(probe[min(above.max() + 1, probe.size - 1)]) * 1.1
    if f_cut > f_max:
        raise RuntimeError(f"||G K gamma|| non scende sotto {bound} entro {f_max} Hz: criterio non applicabile")
    return f_cut


def _tail_phase(net: Network, y: np.ndarray, f_cut: float) -> float:
    """Variazione di fase di F da f_cut a infinito: -sum_k arg(1 - mu_k(f_cut)), mu = autovalori di G K gamma (|mu| < 1)."""
    _, _, gamma, _ = _node_scalars(net, y, np.array([f_cut]))
    K = net.Cn * np.exp(-1j * 2 * np.pi * f_cut * net.delays)
    mu = np.linalg.eigvals(net.G * K * gamma[0][None, :])
    return float(-np.angle(1.0 - mu).sum())


def nyquist_unstable_count(net: Network, y: np.ndarray | None = None, f_max: float = 400.0, df: float = 0.25,
                           max_points: int = 40000, max_step_rad: float = 0.6) -> int:
    """Numero di radici instabili (Re>0) del sistema linearizzato con ritardi; vedi docstring del modulo.
    Se i blocchi locali non sono stabili ritorna -1 (non valutabile con questo criterio).

    Griglia ADATTIVA: parte da passo `df` e infittisce (punti medi) dove la fase salta piu' di `max_step_rad`
    tra due punti vicini. Serve perche' una radice con parte reale minuscola (vicino a Hopf) fa girare la fase
    di pi in un intervallo di frequenze strettissimo: con una griglia fissa la si perde (verificato nei test).
    LIMITE: radici con |Re s| molto piu' piccolo di 2*pi*df (rad/s) possono sfuggire (nei test: radice a 0,14/s
    persa con df=0,5 Hz, trovata con df=0,1). Il caso e' "praticamente sul bordo di Hopf": per quei punti
    la verifica finale e' la simulazione non lineare, o un df piu' fine."""
    if y is None:
        y, _ = net.fixed_point()
    ok, _ = local_blocks_stable(net, y)
    if not ok:
        return -1
    f_cut = _cutoff_frequency(net, y, f_max)
    f = np.arange(0.0, f_cut + df, df)
    ph = _nyquist_phase(net, y, f)
    for _ in range(12):
        d = np.abs(np.angle(np.exp(1j * np.diff(ph))))
        bad = np.where(d > max_step_rad)[0]
        if bad.size == 0 or f.size + bad.size > max_points:
            break
        mid = 0.5 * (f[bad] + f[bad + 1])
        ph_mid = _nyquist_phase(net, y, mid)
        f = np.concatenate([f, mid])
        ph = np.concatenate([ph, ph_mid])
        o = np.argsort(f)
        f, ph = f[o], ph[o]
    phi0 = float(ph[0])                          # 0 o pi (F(0) reale)
    phi = np.unwrap(ph)
    phi = phi - phi[0] + phi0
    end = phi[-1] + _tail_phase(net, y, f[-1])        # fase "a infinito" (F -> 1)
    return max(0, int(round(-(end - phi0) / np.pi)))


@dataclass(frozen=True)
class Regime:
    label: str
    stable: bool
    zero_delay_damping: float
    zero_delay_freq_hz: float
    n_unstable_roots: int
    peak_hz: float
    peak_over_mean: float          # rapporto picco/media della PSD media nella banda: "quanto e' risonante"


# Soglie di classificazione: PROPOSTE (non decise): da dichiarare prima del fit finale.
DAMPING_NOISY_RESONANCE = 0.1       # sotto: risonanza rumorosa vicino a Hopf; sopra: punto fisso molto smorzato


def classify_regime(net: Network, freqs: np.ndarray | None = None) -> Regime:
    """Regime del punto fisso della rete: stabile smorzato / risonanza rumorosa (vicino a Hopf) / instabile (oltre Hopf)."""
    freqs = np.arange(2.0, 30.5, 0.5) if freqs is None else freqs
    y, iso_ok = net.fixed_point()
    zd = zero_delay_modes(net, y)
    nz = nyquist_unstable_count(net, y)
    stable = (nz == 0)
    if not stable:
        return Regime("instabile (oltre Hopf: ciclo limite probabile, il lineare non vale)", False,
                      zd["damping"], zd["freq_hz"], nz, float("nan"), float("nan"))
    S = regional_cross_spectrum(net, freqs, y)
    p = np.real(np.einsum("fii->fi", S)).mean(axis=1)
    lab = ("risonanza rumorosa (vicino a Hopf)" if zd["damping"] < DAMPING_NOISY_RESONANCE
           else "punto fisso stabile molto smorzato")
    return Regime(lab, True, zd["damping"], zd["freq_hz"], 0, float(freqs[np.argmax(p)]), float(p.max() / p.mean()))


def peak_frequency_of(net: Network, freqs: np.ndarray) -> float:
    S = regional_cross_spectrum(net, freqs)
    p = np.real(np.einsum("fii->fi", S)).mean(axis=1)
    return float(freqs[np.argmax(p)])


def sweep(net: Network, param: str, values, freqs: np.ndarray | None = None, **attr_scale) -> list[dict]:
    """Variazione di UN parametro della rete (G, drive, delay_scale, sigma, time_scale...) e misura di frequenza di picco,
    stabilita' (Nyquist) e rapporto picco/media. Base delle diagnosi di origine del ritmo (brief sez. 9):
    G da 0 al valore fittato, ritardi x0.5..1.5, sigma. Per G=0 con compensazione dell'input medio vedi `compensated_g0`."""
    freqs = np.arange(2.0, 30.5, 0.5) if freqs is None else freqs
    rows = []
    for v in values:
        net_v = replace(net, **{param: v})
        net_v._fp = None
        nz = nyquist_unstable_count(net_v)
        if nz != 0:
            rows.append(dict(**{param: v}, stable=False, peak_hz=np.nan, peak_over_mean=np.nan))
            continue
        S = regional_cross_spectrum(net_v, freqs)
        p = np.real(np.einsum("fii->fi", S)).mean(axis=1)
        rows.append(dict(**{param: v}, stable=True, peak_hz=float(freqs[np.argmax(p)]), peak_over_mean=float(p.max() / p.mean())))
    return rows


def compensated_g0(net: Network) -> Network:
    """Rete con G=0 e drive aumentato in modo che il nodo MEDIO abbia lo stesso punto di lavoro che aveva con la rete
    (brief sez. 8: quando si mette G=0 per diagnosi bisogna compensare l'input medio che veniva dalla rete).
    Il drive aggiunto e' l'input medio di rete al punto fisso: mean_i(G * sum_j Cn_ij out_j)."""
    y, _ = net.fixed_point()
    node = net.node
    inp = net.G * (net.Cn @ node.coupling_output(y))
    out = replace(net, G=0.0, drive=net.drive + float(inp.mean()))
    out._fp = None
    return out


def classify_alpha_origin(f_g0: float, f_full: float, f_no_delay: float, tol_hz: float = 1.0) -> str:
    """Etichetta qualitativa (da brief sez. 9) dall'esame delle frequenze di picco in tre condizioni:
    G=0 compensato, rete completa, rete senza ritardi. `tol_hz` e' arbitrario (proposta)."""
    local = abs(f_g0 - f_full) <= tol_hz
    delay = abs(f_no_delay - f_full) > tol_hz
    if local and not delay:
        return "locale (nodo): il picco c'e' gia' a G=0 e non dipende dai ritardi"
    if local and delay:
        return "locale ma modulato dai ritardi"
    if not local and delay:
        return "di rete: emerge con l'accoppiamento e dipende dai ritardi"
    return "di rete: emerge con l'accoppiamento, indipendente dai ritardi (accoppiamento a ritardo nullo basta)"
