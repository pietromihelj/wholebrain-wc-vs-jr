"""Molte partenze lontane con LM a imbuto: N brevi, le migliori continuate. Con e senza lisciatura progressiva.
    python multi.py wc 200"""
import sys, time, warnings
warnings.filterwarnings("ignore")
from comune import *
from src.fit import errore, lm, limiti as lim
from src.modello.parametri import Parametri

nodo, N = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(4)
cfg, mod, rete, veri, d = prepara(nodo)
b = errore.bersaglio(d["train"], d["freqs"], d["tetto"], "cpu")
E = cfg["esplorazione"][nodo]
livelli = {k: v for k, v in mod["parametri"].items() if k in ("G", "beta", "spinta", "scala_tempo", "rumore", "costanti")}

def nuova(rng):
    """Una partenza stabile a caso negli intervalli di esplorazione, col guadagno gia' allineato."""
    while True:
        u = rng.random(4)
        ini = dict(G=float(E["G"][1] * 10 ** (-3 * u[0])), spinta=float(np.interp(u[1], [0, 1], E["spinta"])),
                   scala_tempo=float(E["scala_tempo"][0] * (E["scala_tempo"][1] / E["scala_tempo"][0]) ** u[2]),
                   beta=float(0.02 + 0.8 * u[3]), guadagno=1.0, fondo=1e-9)
        par = Parametri(rete.nodo, rete.Cn.numpy(), livelli, ini, 4, int(rng.integers(1e6)), "cpu")
        rete.azzera()
        try:
            if not rete.stabile(par.fisici()):
                continue
            with torch.no_grad():
                par.p["log_fondo"].fill_(-60.0)
                lp, _ = rete.osserva(rete.spettro_sensori(par.fisici()), par.p["log_guadagno2"], par.p["log_fondo"], b.n_epoche)
                par.p["log_guadagno2"] += torch.median(b.log_psd - lp)
                par.p["log_fondo"].fill_(float(b.log_psd.min()) - 2.0)
            r = lm.residui(rete, par, b)
            if torch.isfinite(r).all():
                return par
        except RuntimeError:
            pass

def vai(par, it, liscio):
    try:
        lm.fit(rete, par, b, it, liscio=liscio)
        r = lm.residui(rete, par, b)
        return float(r @ r)
    except RuntimeError:
        return float("inf")

for nome, fasi in (("liscio", (8.0, 3.0)), ("diretto", (0.0, 0.0))):
    t0 = time.time()
    rng = np.random.default_rng(1)                        # stesse partenze nei due casi
    breve = []
    for k in range(N):
        par = nuova(rng)
        e = vai(par, 15, fasi[0])
        breve.append((e, k, par))
        if (k + 1) % 50 == 0:
            print("%s %d/%d migliore breve %.3g (%ds)" % (nome, k + 1, N, min(breve)[0], time.time() - t0), flush=True)
    breve.sort(key=lambda t: t[0])
    medie = sorted((vai(p, 40, fasi[1]), k, p) for _, k, p in breve[: max(8, N // 8)])
    fine = sorted((vai(p, 250, 0.0), k, p) for _, k, p in medie[:8])
    print("%s FINE: errori %s; sotto1 %d; %ds" % (nome, " ".join("%.3g" % t[0] for t in fine), sum(t[0] < 1 for t in fine), time.time() - t0), flush=True)
    torch.save([p.stato() for _, _, p in fine], "ottimi_%s_%s.pt" % (nodo, nome))
