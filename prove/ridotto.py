"""Imbuto a budget ridotto, con il confronto coi parametri veri sugli stessi dati.
    python ridotto.py wc 71 6 5"""
import sys, time, warnings
warnings.filterwarnings("ignore")
from comune import *
from src.analisi import confronto
from src.fit import errore, imbuto, lm, limiti as lim

nodo, seme, nr, nc = sys.argv[1], *map(int, sys.argv[2:5])
torch.set_num_threads(4)
cfg, mod, rete, veri, d = prepara(nodo, seme, nr, nc)
b = errore.bersaglio(d["train"], d["freqs"], d["tetto"], "cpu")
livelli = {k: v for k, v in mod["parametri"].items() if k in ("G", "beta", "spinta", "scala_tempo", "rumore", "costanti")}
cf = dict(cfg["fit"], imbuto=dict(cfg["fit"]["imbuto"], partenze=40, medie=30, lunghe=150, tieni=6, giri=2, genitori=3, figli=4))
par = finti.modello_vero(rete, nodo, seme)[0]
with torch.no_grad():
    rete.azzera()
    Sx = rete.spettro_sensori(par.fisici())
    par.p["log_fondo"].fill_(float(np.log(0.02 * torch.diagonal(Sx, dim1=1, dim2=2).real.mean().item())))
r = lm.residui(rete, par, b)
vv, _ = confronto.valuta(rete, par, d["validazione"], d["freqs"], d["tetto"])
t0 = time.time()
res = imbuto.cerca(rete, b, livelli, cfg["esplorazione"][nodo], lim.intervalli(cfg["limiti"], nodo), cf, 7)
v, _ = confronto.valuta(rete, res[0]["par"], d["validazione"], d["freqs"], d["tetto"])
print("%s seme %d regioni %d parametri %d: %ds | train %s (vero %.3g) | val %.3g (vero %.3g) | spettro %.3f forza %.2f(vero %.2f)" % (
    nodo, seme, nr, lm.vettore(par).numel(), time.time() - t0, " ".join("%.3g" % x["errore"] for x in res[:4]), float(r @ r),
    v["punteggio"], vv["punteggio"], v["fattore_spettro"], v["forza_sincronia"], vv["forza_sincronia"]), flush=True)
