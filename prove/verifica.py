"""Verifica su un dataset finto NUOVO (altri parametri veri, altre partenze): imbuto LM come integrato nel codice.
    python verifica.py wc 81"""
import sys, time, warnings
warnings.filterwarnings("ignore")
import comune
from comune import *
from src.analisi import confronto
from src.fit import errore, imbuto, limiti as lim

nodo, seme = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(4)
cfg, mod, rete, veri, d = prepara(nodo, seme)
b = errore.bersaglio(d["train"], d["freqs"], d["tetto"], "cpu")
livelli = {k: v for k, v in mod["parametri"].items() if k in ("G", "beta", "spinta", "scala_tempo", "rumore", "costanti")}
t0 = time.time()
res = imbuto.cerca(rete, b, livelli, cfg["esplorazione"][nodo], lim.intervalli(cfg["limiti"], nodo), cfg["fit"], 5)
print("%s seme %d: %ds, errori %s" % (nodo, seme, time.time() - t0, " ".join("%.3g" % r["errore"] for r in res)), flush=True)
for r in res[:3]:
    v, _ = confronto.valuta(rete, r["par"], d["validazione"], d["freqs"], d["tetto"])
    f = r["par"].fisici()
    V = {k: veri[k].numpy() for k in ("spinta", "scala_tempo", "rumore")}
    print("  train+pen %.3g | val %.3g spettro %.3f forza %.2f mappe %s | G %.3g(%.3g) beta %.3g(%.3g) | corr %s" % (
        r["errore"], v["punteggio"], v["fattore_spettro"], v["forza_sincronia"],
        {k[6:]: round(x, 2) for k, x in v.items() if k.startswith("mappa_")},
        float(f["G"]), float(veri["G"]), float(f["beta"].mean()), float(veri["beta"].mean()),
        " ".join("%s %.2f" % (n, confronto.correlazione(f[n].detach().numpy(), V[n])) for n in V)), flush=True)
