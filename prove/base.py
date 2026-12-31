"""Il metodo precedente (Sobol + Adam, 5 partenze) sullo stesso dataset finto di verifica.py.
    python base.py wc 81"""
import sys, time, warnings
warnings.filterwarnings("ignore")
from comune import *
from src.analisi import confronto, esperimento
from src.fit import errore, ottimizzatore, partenze, limiti as lim

nodo, seme = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(4)
cfg, mod, rete, veri, d = prepara(nodo, seme)
b = errore.bersaglio(d["train"], d["freqs"], d["tetto"], "cpu")
intervalli = lim.intervalli(cfg["limiti"], nodo)
t0 = time.time()
inizi = partenze.esplora(rete, b, esperimento.livelli(mod), cfg["esplorazione"][nodo], 1536, 5, (1.0, 1.0), 69, None)
out = []
for j, p in enumerate(inizi):
    par = esperimento.nuovi_parametri(None, rete, mod, p, 69 + j)
    try:
        res = ottimizzatore.fit(rete, par, b, cfg["fit"], intervalli, None)
    except RuntimeError:
        continue
    v, _ = confronto.valuta(rete, par, d["validazione"], d["freqs"], d["tetto"])
    out.append(v)
    print("%s base %d: val %.3g spettro %.3f forza %.2f alfa %.2f" % (nodo, j, v["punteggio"], v["fattore_spettro"], v["forza_sincronia"], v["mappa_alfa"]), flush=True)
print("%s base FINE %ds migliore %.3g" % (nodo, time.time() - t0, min(v["punteggio"] for v in out)), flush=True)
