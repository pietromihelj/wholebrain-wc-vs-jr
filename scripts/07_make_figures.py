"""Figure esplicative. Ogni figura ha titolo, didascalia "Come leggerla" e spiega i termini usati.

Uso:
    python scripts/07_make_figures.py                 # solo le figure di principio (schema del modello, nodo singolo)
    python scripts/07_make_figures.py <nome_run> ...  # + quelle dei run in results/fit/ (fit, connettivita', esplorazione, null)
Scrive in results/principio/figure/ e results/fit/<nome_run>/figure/.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import pipeline, plots  # noqa: E402
from src import versions  # noqa: E402


def main():
    versions.keep(ROOT / "results/principio", *(ROOT / "results/fit" / n / "figure" for n in sys.argv[1:]))
    plots.fig_model_scheme(ROOT / "results/principio/figure/01_schema_modello.png")
    plots.fig_single_node(ROOT / "results/principio/figure/02_nodo_singolo.png")
    print("figure di principio scritte in results/principio/figure/")
    for name in sys.argv[1:]:
        s, a = pipeline.load_run(ROOT / "results/fit" / name / "grezzi")
        out = ROOT / "results/fit" / name / "figure"
        if s.get("error"):
            warnings.warn(f"{name}: {s['error']}")
            continue
        title = f"[{s['model'].upper()}, EEG = {s['observe']}]"
        plots.fig_spectrum_fit(out / "03_spettro_fit.png", a["freqs"], a["target_log"], a["model_log"], a["weights"], title_extra=title)
        nulls_conn = {r["nome"]: r["conn_pearson"] for r in s.get("nulls_summary", s.get("nulls", []))[1:] if r["conn_pearson"] == r["conn_pearson"]}
        plots.fig_connectivity(out / "04_connettivita.png", a["conn_data"], a["conn_model"], ceiling=s.get("conn_ceiling"),
                               null_pearson=nulls_conn)
        if "conn_by_freq" in s:
            plots.fig_connectivity_by_freq(out / "04b_connettivita_per_frequenza.png", a["freqs"], s["conn_by_freq"], s["conn_ceiling_freq"])
        if "explored" in s:
            plots.fig_exploration(out / "05_esplorazione_dal_minimo.png", pipeline.explored_from_summary(s), s["theta"])
        if "nulls" in s:
            plots.fig_nulls(out / "06_null.png", s.get("nulls_summary", s["nulls"]), noise_loss=s.get("spectrum_ceiling_loss"))
        if "subject_log_psd" in a:
            ce = dict(losses=a["spectrum_ceiling_losses"], mean=float(np.mean(a["spectrum_ceiling_losses"])))
            plots.fig_split_half(out / "07_tetto_split_half.png", a["subject_log_psd"], a["freqs"], ce)
        print("figure del run", name, "->", out)


if __name__ == "__main__":
    main()
