"""Costruisce e salva i vincoli anatomici: leadfield 61x68, centroidi e distanze.

Uso (dalla radice della repo, ambiente `wholebrain`):
    python scripts/00_build_anatomy.py
Scrive in data/external/anatomy/ (non versionato).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import anatomy  # noqa: E402
from src import versions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=ROOT / "data/external/enigma/sc_ctx_labels.txt")
    ap.add_argument("--lemon", default=ROOT / "data/raw/lemon")
    ap.add_argument("--out", default=ROOT / "data/external/anatomy")
    a = ap.parse_args()
    out = Path(a.out)
    versions.keep(out)
    out.mkdir(parents=True, exist_ok=True)

    regions = anatomy.load_region_names(a.regions)
    channels = anatomy.load_lemon_channels(a.lemon)
    print(f"{len(regions)} regioni, {len(channels)} canali EEG LEMON (identici in tutti i soggetti)")

    L, n_vert = anatomy.region_leadfield(regions, channels)
    cent = anatomy.region_centroids(regions)
    D = anatomy.pairwise_distances(cent)

    np.save(out / "leadfield_dk68.npy", L)
    np.save(out / "centroids_mm.npy", cent)
    np.save(out / "distances_mm.npy", D)
    (out / "region_names.txt").write_text("\n".join(regions) + "\n", encoding="utf-8")
    (out / "channel_names.txt").write_text("\n".join(channels) + "\n", encoding="utf-8")

    print("leadfield", L.shape, "| vertici sorgente per regione min/mediana/max:",
          n_vert.min(), int(np.median(n_vert)), n_vert.max())
    print("distanze mm: min/mediana/max (fuori diagonale):",
          round(D[D > 0].min(), 1), round(float(np.median(D[D > 0])), 1), round(D.max(), 1))
    print("salvato in", out)


if __name__ == "__main__":
    main()
