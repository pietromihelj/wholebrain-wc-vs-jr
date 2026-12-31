"""Quanto e' largo il bacino della soluzione vera: si parte dai parametri veri disturbati di `r` e si vede se
Adam e LM ci tornano. Inoltre: errore lungo linee casuali attorno al vero (quanti minimi, quanta parte instabile)."""
import sys, time, copy, warnings
warnings.filterwarnings("ignore")
from comune import *
from src.fit import errore, lm, ottimizzatore, limiti as lim
from src.modello.parametri import Parametri

nodo = sys.argv[1]
torch.set_num_threads(4)
cfg, mod, rete, veri, d = prepara(nodo)
b = errore.bersaglio(d["train"], d["freqs"], d["tetto"], "cpu")
rete.azzera()
par0 = vero_par(rete, nodo)
par0.p["log_guadagno2"].data.fill_(0.0)
# guadagno e fondo del vero: minimi quadrati sui soli due parametri
x0 = lm.vettore(par0)
with torch.no_grad():
    Sx = rete.spettro_sensori(par0.fisici())
    par0.p["log_fondo"].fill_(float(np.log(0.02 * torch.diagonal(Sx, dim1=1, dim2=2).real.mean().item())))
x0 = lm.vettore(par0)
r = lm.residui(rete, par0, b)
print("errore del vero %.3f, parametri %d" % (float(r @ r), x0.numel()), flush=True)

def errore_in(x):
    lm.scrivi(par0, x); rete.azzera()
    if not rete.stabile(par0.fisici()):
        return np.nan
    r = lm.residui(rete, par0, b)
    return float(r @ r)

gen = torch.Generator().manual_seed(0)
for k in range(6):                                   # linee casuali, ampiezza +-1
    u = torch.randn(x0.shape, generator=gen, dtype=torch.float64); u /= u.pow(2).mean().sqrt()
    t = np.linspace(-1, 1, 81)
    e = np.array([errore_in(x0 + float(a) * u) for a in t])
    ok = np.isfinite(e)
    minimi = sum(1 for i in range(1, 80) if ok[i-1] and ok[i] and ok[i+1] and e[i] < e[i-1] and e[i] < e[i+1])
    print("linea %d: stabile %.0f%%, minimi locali %d, errore a r=0.1 %.3g, a r=0.3 %.3g" % (
        k, 100 * ok.mean(), minimi, e[44], e[52]), flush=True)

intervalli = lim.intervalli(cfg["limiti"], nodo)
for raggio in (0.05, 0.15, 0.3, 0.6):
    for prova in range(4):
        u = torch.randn(x0.shape, generator=gen, dtype=torch.float64)
        x = x0 + raggio * u
        while not np.isfinite(errore_in(x)):
            u = torch.randn(x0.shape, generator=gen, dtype=torch.float64); x = x0 + raggio * u
        inizio = errore_in(x)
        esiti = []
        lm.scrivi(par0, x); rete.azzera(); t0 = time.time()
        res = ottimizzatore.fit(rete, par0, b, dict(cfg["fit"], passi=800, margine={}, tappe={}), intervalli)
        rr = lm.residui(rete, par0, b); esiti.append("adam %.3g (%ds)" % (float(rr @ rr), time.time() - t0))
        lm.scrivi(par0, x); t0 = time.time()
        esiti.append("lm %.3g (%ds)" % (lm.fit(rete, par0, b, 100), time.time() - t0))
        print("raggio %.2f: partenza %.3g -> %s" % (raggio, inizio, ", ".join(esiti)), flush=True)
