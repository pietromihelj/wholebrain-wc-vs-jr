"""Fase `anatomia`: con anatomia vera costruisce leadfield, centroidi e distanze (serve MNE); con quella finta
non fa nulla."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utili.contesto import da_riga_di_comando  # noqa: E402
from src.utili.esecuzioni import RADICE  # noqa: E402


def esegui(ctx):
    a = ctx.cfg["anatomia"]
    if a["sorgente"] != "vera":
        print("anatomia finta: nulla da costruire")
        return
    radice = RADICE / a.get("radice", "data/external")
    out = radice / "anatomy"
    if (out / "leadfield_dk68.npy").exists():
        print(f"anatomia gia' presente in {out}")
        return
    servono = [radice / "enigma/sc_ctx.npy", radice / "enigma/sc_ctx_labels.txt", RADICE / ctx.cfg["dati"]["lemon_radice"]]
    mancano = [str(p) for p in servono if not p.exists()]
    if mancano:
        raise SystemExit("mancano i file per costruire l'anatomia: " + ", ".join(mancano))
    from src.anatomia import leadfield, ritardi
    regioni = [l.strip() for l in open(radice / "enigma/sc_ctx_labels.txt", encoding="utf-8") if l.strip()]
    canali = leadfield.load_lemon_channels(RADICE / ctx.cfg["dati"]["lemon_radice"])
    L, _ = leadfield.region_leadfield(regioni, canali)
    cen = leadfield.region_centroids(regioni)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "leadfield_dk68.npy", L)
    np.save(out / "centroids_mm.npy", cen)
    np.save(out / "distances_mm.npy", ritardi.distanze(cen))
    (out / "channel_names.txt").write_text("\n".join(canali) + "\n", encoding="utf-8")
    print(f"anatomia scritta in {out}")


if __name__ == "__main__":
    esegui(da_riga_di_comando(__doc__))
