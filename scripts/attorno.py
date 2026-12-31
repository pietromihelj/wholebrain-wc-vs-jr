"""Fase `attorno`: variazioni di un parametro alla volta attorno al migliore e nuovi fit da li'."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analisi import attorno, confronto, esperimento, piano  # noqa: E402
from src.figure import analisi as fig  # noqa: E402
from src.utili import monitor  # noqa: E402
from src.utili.contesto import da_riga_di_comando  # noqa: E402
from src.utili.esecuzioni import impronta  # noqa: E402


def esegui(ctx):
    dati = esperimento.apri_dati(ctx)
    cfg, a = ctx.cfg, ctx.cfg["attorno"]
    for nodo in cfg["nodi"]:
        res = esperimento.esegui_variante(ctx, nodo, "completo", cfg["modello"], cfg["fit"], dati)
        if not res:
            continue
        rete = esperimento.prepara_rete(ctx, nodo, cfg["modello"], dati["freqs"])
        studi, rifit = {}, []
        fatti = ctx.run.cartella("attorno", "grezzi")             # i nuovi fit sono lenti: non si rifanno
        nomi = [n for n in a["parametri"] if n in ("G", "beta", "spinta", "scala_tempo", "rumore") or n in rete.nodo.COSTANTI]
        diario = monitor.Diario(ctx.run.cartella_base, piano.lavoro(cfg, "attorno", nodo, "attorno"), fatti)
        for i, nome in enumerate(nomi):
            diario.scrivi(True, frazione=i / len(nomi))
            diario.nota(f"parametro {nome}")
            studi[nome] = attorno.varia(ctx, rete, cfg["modello"], res[0], nome, a["fattori"], dati)
            for x in a.get("riparti_da", []):
                f = fatti / f"{nodo}_{nome}_{impronta([x, a['passi'], res[0]['train']['punteggio']])}.json"
                if f.exists():
                    r = json.loads(f.read_text(encoding="utf-8"))
                else:
                    r = attorno.riparti(ctx, rete, cfg["modello"], res[0], nome, x, cfg["fit"], a["passi"], dati)
                    f.write_text(json.dumps(r), encoding="utf-8")
                if r:
                    rifit.append(dict(parametro=nome, **r))
        diario.fine()
        fig.figura_attorno(ctx.run.cartella("attorno", "figure") / f"{nodo}.png", studi, nodo.upper())
        rep = [f"# Attorno all'ottimo, {nodo.upper()} (train)", ""]
        for nome, righe in studi.items():
            rep += [f"## {nome}", "", confronto.tabella(righe, ["fattore", "stabile", "punteggio", "fattore_spettro",
                                                               "mappa_alfa", "forza_sincronia", "picco_globale_modello"]), ""]
        if rifit:
            rep += ["## Nuovi fit da valori vicini", "",
                    confronto.tabella(rifit, ["parametro", "fattore_di_partenza", "valore_finale", "punteggio"]), ""]
        (ctx.run.cartella("attorno", "report") / f"{nodo}.md").write_text("\n".join(rep), encoding="utf-8")
        print(f"{nodo}: studio attorno all'ottimo su {', '.join(studi)}")


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
