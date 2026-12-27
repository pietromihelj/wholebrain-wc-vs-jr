"""Lettura delle config (yaml) -> oggetti del codice. Cosi' i parametri vivono nel file, non sparsi nel codice.

`configs/base.yaml`  : anatomia (decisioni gia' prese) + seed + dati.
`configs/models.yaml`: parametri dei nodi, limiti dei parametri liberi, impostazioni di fit e null.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .fitting import FitSpec
from .synthetic import Anatomy

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict:
    with open(Path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_configs(base: str = "configs/base.yaml", models: str = "configs/models.yaml") -> dict:
    return dict(base=load_yaml(ROOT / base), models=load_yaml(ROOT / models))


def fitspec_from_config(model: str, anatomy: Anatomy, cfg: dict | None = None, variant: str | None = None, **over) -> FitSpec:
    """FitSpec con parametri letti dai yaml. `variant` ('wc_slow'/'wc_fast') restringe i limiti come da models.yaml.
    `over` sovrascrive qualunque campo di FitSpec (null: connectome=..., delays_D=..., delay_scale=...)."""
    cfg = cfg or load_configs()
    m, base, fit = cfg["models"][model], cfg["base"], cfg["models"]["fit"]
    preset = over.pop("bounds_preset", "wide")
    bounds = {k: tuple(v) for k, v in (m["wide_bounds"] if preset == "wide" else m["bounds"]).items()}
    if variant:
        bounds.update({k: tuple(v) for k, v in m["variants"][variant].items()})
    lo, hi = fit["band_hz"]
    freqs = np.arange(lo, hi + 1e-9, fit["freq_step_hz"])
    kw = dict(model=model, anatomy=anatomy, v=float(base["anatomy"]["conduction_velocity_m_s"]),
              normalization=base["anatomy"]["connectome"]["normalization"], freqs=freqs,
              weight_scheme=fit["weights"], bounds=bounds, bounds_preset=preset, node_kw=dict(m["node"]), sigma=float(fit["sigma_dynamic"]))
    over_node = over.pop("node_kw", None)                  # si SOMMA ai parametri del nodo (es. observe="E-I")
    if over_node:
        kw["node_kw"] = {**kw["node_kw"], **over_node}
    kw.update(over)
    return FitSpec(**kw)
