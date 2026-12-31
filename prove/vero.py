"""(1) Che metriche ottengono i parametri VERI? (2) Quanto costa un residuo a grandezza reale (68 regioni, 61 canali)?"""
import time, warnings
warnings.filterwarnings("ignore")
from comune import *
from src.analisi import confronto
from src.fit import errore, lm

torch.set_num_threads(8)
for nodo in ("wc", "jr"):
    for seme in (71, 81):
        cfg, mod, rete, veri, d = prepara(nodo, seme)
        par = finti.modello_vero(rete, nodo, seme)[0]
        with torch.no_grad():
            rete.azzera()
            Sx = rete.spettro_sensori(par.fisici())
            par.p["log_fondo"].fill_(float(np.log(0.02 * torch.diagonal(Sx, dim1=1, dim2=2).real.mean().item())))
        v, _ = confronto.valuta(rete, par, d["validazione"], d["freqs"], d["tetto"])
        print("%s %d VERO: val %.3g forza %.2f alfa %.2f media %.2f" % (nodo, seme, v["punteggio"], v["forza_sincronia"], v["mappa_alfa"], v["mappa_media"]), flush=True)

an = carica.finta(68, 61, 1)
for nodo in ("wc", "jr"):
    rete = Rete(nodo, connettoma.prepara(an.C, an.D, "log", "vero", 69), ritardi.prepara(an.D, "veri"), an.L, spettro.FREQS,
                5.0, 2.0, cfg["modello"]["lettura"][nodo], 0.0, "cpu")
    par, f = finti.modello_vero(rete, nodo, 71)
    t = []
    for _ in range(3):
        t0 = time.time()
        with torch.no_grad():
            rete.osserva(rete.spettro_sensori(par.fisici()), par.p["log_guadagno2"], par.p["log_fondo"], np.array([230.0]))
        t.append(time.time() - t0)
    t0 = time.time(); rete.stabile(par.fisici()); s = time.time() - t0
    n = lm.vettore(par).numel()
    print("%s reale: un calcolo %.2f s, stabilita' %.2f s, parametri %d, Jacobiana %.1f min" % (nodo, min(t), s, n, n * min(t) / 60), flush=True)
