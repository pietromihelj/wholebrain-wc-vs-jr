"""Jacobiana dei residui a LOTTI: derivate esatte in avanti, molti parametri insieme (su GPU e' cio' che conta).

L'equilibrio si deriva con un passo di Newton dal punto gia' risolto (li' il residuo e' nullo, quindi la derivata
e' quella esatta). Tutto il resto e' algebra senza cicli, che torch vettorizza con `vmap`. Con precisione "singola"
lo spettro e la Jacobiana usano float32 (scarto misurato circa 1e-5); l'equilibrio resta in doppia.
"""
from __future__ import annotations

import torch
from torch.func import jvp, vmap


def jacobiana(rete, par, b, liscio: float, extra, residui_da, lotto: int = 32, precisione: str = "singola",
              temperatura: float = 1.0):
    """(n residui, n parametri) in float64. `rete.v` deve essere l'equilibrio dei parametri attuali."""
    tipo = torch.float32 if precisione == "singola" else torch.float64
    r = rete.in_singola() if precisione == "singola" else rete
    originali, liberi = par.p, par.liberi()
    forme = [(k, p.shape, p.numel()) for k, p in liberi.items()]
    fermi = {k: p.detach().to(tipo) for k, p in originali.items() if k not in liberi}
    x = torch.cat([p.detach().reshape(-1) for p in liberi.values()]).to(tipo)
    v = rete.v.detach().to(tipo)

    def dizionario(y):
        out, i = dict(fermi), 0
        for k, forma, n in forme:
            out[k] = y[i:i + n].reshape(forma)
            i += n
        return out

    try:
        with torch.no_grad():
            par.p = dizionario(x)
            f0 = par.fisici(temperatura)
            ctx0 = r.contesto(f0)
            inversa = torch.linalg.inv(r.nodo.jacobiana(v, ctx0))
            base = r.base_lineare(v - inversa @ r.nodo.residuo(v, ctx0), ctx0, f0)      # una volta sola

        def g(y):
            par.p = dizionario(y)
            f = par.fisici(temperatura)
            ctx = r.contesto(f)
            vv = v - inversa @ r.nodo.residuo(v, ctx)
            lp, ecc = r.osserva(r.spettro_da(vv, ctx, f, base), par.p["log_guadagno2"], par.p["log_fondo"], b.n_epoche)
            return residui_da(par, f, lp, ecc, b, liscio, extra)

        direzioni = torch.eye(x.numel(), dtype=tipo, device=x.device)
        J = vmap(lambda t: jvp(g, (x,), (t,))[1], chunk_size=max(1, int(lotto)))(direzioni).T
    finally:
        par.p = originali
    return torch.nan_to_num(J.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
