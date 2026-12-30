"""Fase `dati`: LEMON -> misure per soggetto (o dati finti con verita' nota), divisione in tre, tetti."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import confronto, esperimento  # noqa: E402
from src.dati import divisione, estrazione, finti  # noqa: E402
from src.misure import spettro  # noqa: E402
from src.utili.contesto import da_riga_di_comando  # noqa: E402
from src.utili.esecuzioni import RADICE  # noqa: E402
from src.utili.progresso import P  # noqa: E402


def esegui(ctx):
    d = ctx.cfg["dati"]
    f, div = ctx.file_dati()
    if f.exists():
        print(f"dati gia' presenti: {f}")
    elif d["sorgente"] == "lemon":
        radice = RADICE / d["lemon_radice"]
        if not radice.exists():
            raise SystemExit(f"LEMON non trovato in {radice} (su questo PC i dati non ci sono)")
        P.open("estrazione LEMON", 1, two_lines=False)
        with P.fit("soggetti"):
            nomi, saltati = estrazione.estrai_lemon(radice, RADICE / d["soggetti"], f, d.get("minimo_epoche", 30),
                                                    d.get("processi", 1), lambda i, n: P.frac(i / n))
        P.close()
        rep = [f"soggetti usati {len(nomi)}, saltati {len(saltati)}"] + [f"- {s}: {why}" for s, why in saltati]
        (ctx.run.cartella("dati", "report") / "estrazione.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    else:
        fin = d["finti"]
        mod = ctx.cfg["modello"]
        rete = esperimento.prepara_rete(ctx, fin["nodo"], mod, spettro.FREQS)
        par, veri = finti.modello_vero(rete, fin["nodo"], ctx.cfg["seme"] + 1)
        finti.genera(f, rete, veri, fin["soggetti"], fin["epoche"], ctx.cfg["seme"])
        (f.parent / "verita.json").write_text(json.dumps({k: v.cpu().numpy().tolist() for k, v in veri.items() if k != "costanti"}),
                                              encoding="utf-8")
    dati = esperimento.apri_dati(ctx)
    tetto = confronto.tetto_dati(dati["meta_a"], dati["meta_b"], dati["freqs"])
    rep = ["# Dati", "", f"- file: {f.name}; divisione: {div.name}",
           f"- tetto (due meta' del train): fattore di spettro {tetto['fattore_spettro']:.3f}, mappa alfa {tetto['mappa_alfa']:.3f}",
           f"- tetti usati nell'errore: spettro {dati['tetto'][0]:.3g}, sincronia {dati['tetto'][1]:.3g}"]
    (ctx.run.cartella("dati", "report") / "dati.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep[2:]))


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
