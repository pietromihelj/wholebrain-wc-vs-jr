"""Quadro completo di un fit, banda per banda: lo spettro (fittato) e la sincronia (mai usata nel fit).

Uso (dopo 06_fit_baseline.py, pochi secondi o pochi minuti, non rifitta):
    python scripts/11_full_picture.py lemon_wc_E_wc_slow lemon_wc_E_wc_fast lemon_jr

Per delta (2-3), theta (4-7), alfa (8-13), beta (14-30) e tutto (2-30 Hz):
  - errore dello spettro: di quante volte, tipicamente, il modello sbaglia la potenza (1 = perfetto), accanto alla stessa
    cifra tra due meta' dei soggetti (il meglio che si puo' chiedere);
  - sincronia: correlazione modello-dati tra le coppie di elettrodi (matrici mediate nella banda), accanto al tetto
    meta' A contro meta' B;
  - se il run ha lo split-half: la sincronia del modello fittato su meta' A contro la meta' B.
Scrive results/fit/<nome_run>/{tabelle,report,figure}/quadro_completo.*
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import connectivity, fitting, lemon, observation, pipeline  # noqa: E402
from src import versions  # noqa: E402
from src.config import fitspec_from_config  # noqa: E402
from src.synthetic import load_real_anatomy  # noqa: E402

BANDS = [("delta 2-3", 2, 3), ("theta 4-7", 4, 7), ("alfa 8-13", 8, 13), ("beta 14-30", 14, 30), ("tutto 2-30", 2, 30)]


def pearson(A, B) -> float:
    return connectivity.topography_similarity(A, B)["pearson"] if np.ptp(A) > 0 and np.ptp(B) > 0 else float("nan")


def typical_factor(diff_log) -> float:
    """Errore quadratico medio sul log, riportato come fattore (1,2 = sbaglia tipicamente del 20%)."""
    return float(np.exp(np.sqrt(np.mean(np.asarray(diff_log) ** 2))))


def split_half_sync(s, arr, full, args) -> list:
    """Per ogni ripetizione dello split-half del fit: (matrici del modello fittato su A, indici di B)."""
    rows = s.get("split_half") or []
    if not rows or "subject_log_psd" not in arr:
        return []
    node_kw = {"observe": s["observe"]} if s["model"] == "wc" else {}
    spec = fitspec_from_config(s["model"], load_real_anatomy(ROOT / "data/external"), variant=args.get("variant"), node_kw=node_kw,
                               freqs=arr["freqs"], bounds_preset=s["bounds_preset"], window_s=lemon.EPOCH_S)
    lp = arr["subject_log_psd"]
    splits = fitting.split_half_subjects(lp.shape[0], args.get("split_half", len(rows)), args.get("seed", 69))
    out = []
    for row in rows:
        if row.get("stuck"):
            continue
        A, B = splits[row["rep"]]
        theta = (row["G"], row["drive"], row["time_scale"], row.get("gamma", 0.0))
        p, _ = fitting.predict_psd_dyn(spec, *theta)
        if p is None:
            continue
        inner = observation.fit_gain_floor(p, lp[A].mean(0), spec.weights, spec.n_ch, spec.with_floor)   # come nel fit su A
        cm, _ = pipeline.connectivity_by_freq(spec, dict(zip(("G", "drive", "time_scale", "gamma"), theta)),
                                              inner["gain"], inner["floor"], full.mean(0))
        if cm is not None:
            out.append((cm, B))
    return out


def picture(run: Path, features_path: Path):
    s, arr = pipeline.load_run(run / "grezzi")
    if s.get("error") or "conn_model_freq" not in arr:
        print(f"{run.name}: {s.get('error', 'il run non ha la sincronia a tutte le frequenze')}, salto")
        return None
    z = np.load(features_path, allow_pickle=True)
    full, lp, freqs = z["imcoh_full"], z["log_psd"], arr["freqs"]
    if not np.allclose(full.mean(0), arr["conn_data_freq"], atol=1e-5):
        raise SystemExit(f"{run.name}: i dati in {features_path.name} non sono quelli usati dal fit")
    D, M, data_ic, model_ic = arr["target_log"], arr["model_log"], arr["conn_data_freq"], arr["conn_model_freq"]
    halves = split_half_sync(s, arr, full, s.get("args", {}))
    splits = fitting.split_half_subjects(lp.shape[0], 50, 69)
    rows = []
    for name, lo, hi in BANDS:
        m = (freqs >= lo) & (freqs <= hi)
        per_subject = full[:, m].mean(1)
        row = dict(banda=name,
                   spettro_errore=typical_factor(M[m] - D[m]),
                   spettro_tra_meta=float(np.mean([typical_factor(lp[A][:, m].mean(0) - lp[B][:, m].mean(0)) for A, B in splits])),
                   sincronia_modello=pearson(data_ic[m].mean(0), model_ic[m].mean(0)),
                   sincronia_tetto=connectivity.split_half_reproducibility(per_subject)["mean"])
        if halves:
            row["sincronia_split_half"] = float(np.mean([pearson(cm[m].mean(0), per_subject[B].mean(0)) for cm, B in halves]))
        rows.append(row)
    table = pd.DataFrame(rows)

    for d in ("tabelle", "report", "figure"):
        (run / d).mkdir(parents=True, exist_ok=True)
    table.to_csv(run / "tabelle" / "quadro_completo.csv", index=False)
    head = list(table.columns)
    lines = [f"# Quadro completo, run {run.name}", "",
             "Spettro: fattore di errore sulla potenza (1 = perfetto). Sincronia: correlazione (1 = perfetto); non usata nel fit.", "",
             "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    lines += ["| " + " | ".join(r[h] if h == "banda" else f"{r[h]:.2f}" for h in head) + " |" for r in rows]
    (run / "report" / "quadro_completo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), facecolor="white")
    x = np.arange(len(rows))
    ax[0].bar(x - 0.2, table.spettro_errore - 1, 0.4, color="#1f5fa6", label="modello contro dati")
    ax[0].bar(x + 0.2, table.spettro_tra_meta - 1, 0.4, color="#9aa3ad", label="meta' A contro meta' B")
    ax[0].set_title("A  Errore dello spettro (usato nel fit; piu' basso = meglio)", loc="left")
    ax[0].set_ylabel("errore tipico sulla potenza (0,2 = 20%)")
    ax[1].bar(x - 0.27, table.sincronia_modello, 0.27, color="#1f5fa6", label="modello contro dati")
    if halves:
        ax[1].bar(x, table.sincronia_split_half, 0.27, color="#c2410c", label="fit su A, verifica su B")
    ax[1].bar(x + 0.27, table.sincronia_tetto, 0.27, color="#9aa3ad", label="tetto: dati A contro dati B")
    ax[1].axhline(0, color="#1f2933", lw=0.7)
    ax[1].set_title("B  Sincronia (mai usata nel fit; piu' alto = meglio)", loc="left")
    ax[1].set_ylabel("correlazione tra coppie di elettrodi")
    for axis in ax:
        axis.set_xticks(x, table.banda); axis.legend(frameon=False, fontsize=9); axis.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, "Come leggerla: il grigio e' il meglio che i dati permettono; il modello va bene se le sue barre gli si avvicinano "
                          "in tutte le bande, in A e in B.", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(run / "figure" / "quadro_completo.png", dpi=140)
    plt.close(fig)
    print("\n".join(lines) + "\n")
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="nomi in results/fit/ (o percorsi di cartelle di run)")
    ap.add_argument("--features", default=str(ROOT / "data/processed/lemon_ec_features.npz"))
    a = ap.parse_args()
    for name in a.runs:
        run = Path(name) if Path(name).is_dir() else ROOT / "results/fit" / name
        if not (run / "grezzi" / "summary.json").exists():
            print(f"{name}: nessun risultato in {run}, salto")
            continue
        versions.keep(run)
        picture(run, Path(a.features))


if __name__ == "__main__":
    main()
