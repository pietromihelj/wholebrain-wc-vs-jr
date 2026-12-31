"""Orchestratore della pipeline: sceglie e lancia le fasi scritte in `configs/pipeline.yaml`.

    python esegui.py                          esegue le fasi elencate nella configurazione
    python esegui.py --prova                  versione minuscola con dati finti, per controllare che giri
    python esegui.py --fasi fit ablazioni     solo alcune fasi
    python esegui.py --fasi test --conferma-test
    python monitor.py --segui                 come stanno andando (o results/monitor.html nel browser)
"""
import importlib.util
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent
sys.path.insert(0, str(RADICE))
from src.analisi import piano  # noqa: E402
from src.utili import monitor  # noqa: E402
from src.utili.contesto import Contesto, argomenti, leggi_config  # noqa: E402

FASI = dict(anatomia="anatomia", dati="dati", controlli="controlli", fit="fit", ablazioni="ablazioni", attorno="attorno",
            bacini="bacini", test="test_finale")


def fase(nome: str):
    spec = importlib.util.spec_from_file_location(f"fase_{nome}", RADICE / "scripts" / f"{FASI[nome]}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def main(argv=None):
    ap = argomenti(__doc__)
    ap.add_argument("--fasi", nargs="+", choices=list(FASI), help="default: quelle della configurazione")
    ap.add_argument("--conferma-test", action="store_true")
    a = ap.parse_args(argv)
    ctx = Contesto(leggi_config(a.config, a.prova))
    print(f"esecuzione: {ctx.run.cartella_base}  (dispositivo: {ctx.device})")
    scelte = a.fasi or ctx.cfg["fasi"]
    base = ctx.run.cartella("monitor")
    (base / "macchina.json").write_text(f'{{"in_parallelo": {int(ctx.cfg.get("in_parallelo", 1))}}}', encoding="utf-8")
    monitor.dichiara(ctx.run.cartella_base, piano.tutti(ctx.cfg, scelte))
    print(f"monitor: {ctx.run.radice / 'monitor.html'}  (oppure: python monitor.py --segui)")
    for nome in [f for f in FASI if f in scelte]:                 # sempre nell'ordine della pipeline
        print(f"\n=== {nome} ===", flush=True)
        if nome == "test":
            fase(nome).esegui(ctx, a.conferma_test)
        else:
            fase(nome).esegui(ctx)


if __name__ == "__main__":
    main()
