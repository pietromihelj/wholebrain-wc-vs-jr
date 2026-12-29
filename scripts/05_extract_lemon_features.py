"""Estrazione delle feature LEMON (occhi chiusi) per soggetto: log-spettro per canale e connettivita' immaginaria (alfa e tutte le frequenze).

Uso (sul PC con i dati, dalla radice):
    python scripts/05_extract_lemon_features.py                       # tutti i 143 giovani
    python scripts/05_extract_lemon_features.py --limit 5             # prova su 5 soggetti
Scrive data/processed/lemon_ec_features.npz  (non versionato) con:
    log_psd (soggetti, 29 frequenze, 61 canali), imcoh (soggetti, 61, 61; alfa), imcoh_full (soggetti, 29, 61, 61), n_eye, freqs, subjects, ch_names, n_epochs, bad
e results/qc_lemon/report/lemon_features_report.md (soggetti usati/saltati, epoche, canali interpolati).

Cosa fa per ogni soggetto (src/lemon.py): legge il BrainVision, interpola i canali anomali (cercati dopo passa-alto 1 Hz e riferimento medio), riferimento medio,
filtro 1-40 Hz, resample a 250 Hz, ICA per togliere le componenti degli occhi, epoche da 2 s dei blocchi occhi chiusi (senza la prima di ogni blocco), scarta le epoche con picco-picco > 150 uV.
Le soglie sono PROPOSTE (vedi memory/volatile.md): si cambiano da riga di comando.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import lemon  # noqa: E402
from src import versions  # noqa: E402
from src.progress import P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lemon-root", default=str(ROOT / "data/raw/lemon"))
    ap.add_argument("--subjects", default=str(ROOT / "configs/lemon_subjects_young.txt"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/lemon_ec_features.npz"))
    ap.add_argument("--limit", type=int, default=None, help="usa solo i primi N soggetti")
    ap.add_argument("--ptp-uv", type=float, default=lemon.PTP_THRESHOLD_UV, help="soglia picco-picco per scartare un'epoca")
    ap.add_argument("--z-thr", type=float, default=lemon.Z_THRESHOLD, help="soglia z robusta per canali anomali")
    ap.add_argument("--min-epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1, help="soggetti in parallelo (circa 5 GB di RAM ciascuno)")
    a = ap.parse_args()
    versions.keep(a.out, ROOT / "results/qc_lemon/report")
    ids = [l.strip() for l in open(a.subjects, encoding="utf-8") if l.strip() and not l.startswith("#")]
    if a.limit:
        ids = ids[: a.limit]
    dirs = [Path(a.lemon_root) / s for s in ids]
    missing = [d.name for d in dirs if not d.exists()]
    if missing:
        sys.exit(f"cartelle soggetto mancanti ({len(missing)}): {missing[:5]} ...  (controlla --lemon-root)")
    grid = np.arange(2.0, 30.01, 1.0)
    P.open("estrazione", len(dirs), two_lines=False)
    seen = [0, 0]                                               # soggetti finiti, saltati gia' mostrati

    def on_subject(done, total, skipped):
        for s, why in skipped[seen[1]:]:
            warnings.warn(f"saltato {s}: {why}")             # nel log; a schermo resta il conteggio
        seen[1] = len(skipped)
        P.part(f"soggetti {done}/{total} | scartati {len(skipped)}")
        while seen[0] < done:
            with P.fit(""):
                pass
            seen[0] += 1

    out = lemon.extract_group_features(dirs, grid, min_epochs=a.min_epochs, ptp_thr_uv=a.ptp_uv, z_thr=a.z_thr,
                                       verbose=False, on_subject=on_subject, workers=a.workers)
    on_subject(len(dirs), len(dirs), out["skipped"])
    P.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, log_psd=out["log_psd"], imcoh=out["imcoh"], imcoh_full=out["imcoh_full"], n_eye=out["n_eye"], freqs=out["freqs"], subjects=np.array(out["subjects"]),
             ch_names=np.array(out["ch_names"]), n_epochs=out["n_epochs"], bad=np.array(out["bad"]))
    n_bad = [len([b for b in x.split(",") if b]) for x in out["bad"]]
    rep = ["# Estrazione feature LEMON", "",
           f"- soggetti usati: {len(out['subjects'])} su {len(ids)}",
           f"- epoche buone per soggetto: mediana {int(np.median(out['n_epochs']))}, min {out['n_epochs'].min()}, max {out['n_epochs'].max()}",
           f"- soglie: picco-picco {a.ptp_uv} uV, z robusta {a.z_thr}, minimo epoche {a.min_epochs}",
           f"- canali interpolati per soggetto: media {np.mean(n_bad):.1f}, max {max(n_bad)}",
           f"- componenti ICA degli occhi tolte per soggetto: media {out['n_eye'].mean():.1f}, soggetti senza {int((out['n_eye'] == 0).sum())}"]
    if out["skipped"]:
        rep += ["", "## Saltati", ""] + [f"- {s}: {why}" for s, why in out["skipped"]]
    (ROOT / "results/qc_lemon/report").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/qc_lemon/report/lemon_features_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    print("scritto", a.out)


if __name__ == "__main__":
    main()
