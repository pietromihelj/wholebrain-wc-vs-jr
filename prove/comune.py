import sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from pathlib import Path
from src.anatomia import carica, connettoma, ritardi
from src.dati import divisione, finti
from src.fit import errore
from src.misure import spettro
from src.modello.rete import Rete
from src.utili.contesto import leggi_config

def prepara(nodo, seme=71, regioni=6, canali=5):
    cfg = leggi_config(Path(__file__).resolve().parents[1] / "configs/pipeline.yaml")
    mod = cfg["modello"]
    an = carica.finta(regioni, canali, 1)
    rete = Rete(nodo, connettoma.prepara(an.C, an.D, "log", "vero", 69), ritardi.prepara(an.D, "veri"), an.L, spettro.FREQS,
                mod["velocita"], 2.0, mod["lettura"][nodo], 0.0, "cpu")
    _, veri = finti.modello_vero(rete, nodo, seme)
    tmp = Path(tempfile.mkdtemp())
    f = finti.genera(tmp / "d.npz", rete, veri, 140, 230, 69)
    d = divisione.carica(f, tmp / "div.json", 69)
    shutil.rmtree(tmp)
    d["tetto"] = errore.tetti(d["meta_a"], d["meta_b"], d["freqs"])
    return cfg, mod, rete, veri, d

def vero_par(rete, nodo):
    """I parametri veri usati per generare i dati, come oggetto `Parametri` modificabile."""
    par, _ = finti.modello_vero(rete, nodo, 71)
    return par
