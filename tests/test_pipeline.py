"""Versionamento e pipeline intera in miniatura (dati finti)."""
import csv
import shutil

import numpy as np
import pytest
import yaml

import esegui
from src.fit import limiti
from src.utili import esecuzioni
from src.utili.contesto import leggi_config, unisci

CFG = esecuzioni.RADICE / "configs" / "pipeline.yaml"


def test_versioni(tmp_path):
    cfg = dict(nome="x", versione=1, seme=1, modello={"a": 1}, ablazioni=["rete"])
    a = esecuzioni.Esecuzione(cfg, tmp_path)
    assert esecuzioni.Esecuzione(dict(cfg, ablazioni=[]), tmp_path).cartella_base == a.cartella_base      # riprende
    b = esecuzioni.Esecuzione(dict(cfg, versione=2), tmp_path)
    c = esecuzioni.Esecuzione(dict(cfg, modello={"a": 2}), tmp_path)
    assert len({a.cartella_base, b.cartella_base, c.cartella_base}) == 3
    righe = list(csv.DictReader(open(tmp_path / "registro.csv", encoding="utf-8")))
    assert "modello.a: 1 -> 2" in righe[-1]["cambiato"]
    info = a.info_file.read_text().replace(esecuzioni.impronta_codice(), "vecchio")
    a.info_file.write_text(info)
    with pytest.raises(SystemExit, match="versione"):
        esecuzioni.Esecuzione(cfg, tmp_path)


def test_limiti_morbidi():
    import torch
    lim = limiti.intervalli({"wc": {"spinta": {"min": 1.0, "max": 3.0}, "G": {"min": None, "max": None}}}, "wc")
    assert lim == {"spinta": (0.7, 3.3, 2.0)}
    f = lambda v: dict(G=torch.tensor(1.0), spinta=torch.tensor([v]), scala_tempo=torch.tensor([1.0]), costanti={})
    assert float(limiti.penalita(f(3.2), lim)) == 0 and float(limiti.penalita(f(4.3), lim)) == pytest.approx(0.25)
    assert limiti.fuori(f(4.3), lim)[0]["parametro"] == "spinta"


@pytest.mark.slow
def test_pipeline_intera_in_miniatura(tmp_path):
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    cfg["fasi"] = cfg["fasi"] + ["bacini"]
    cfg["prova"] = unisci(cfg["prova"], dict(risultati=str(tmp_path), iperparametri={"fit.peso_regioni": [0.1, 2.0]},
                                             controlli=dict(recupero=True), in_parallelo=2))
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    shutil.copy(CFG.parent / "limiti.yaml", tmp_path / "limiti.yaml")
    esegui.main([str(tmp_path / "p.yaml"), "--prova"])
    esegui.main([str(tmp_path / "p.yaml"), "--prova", "--fasi", "test", "--conferma-test"])
    base = next((tmp_path / "prove" / "esecuzioni").iterdir())
    for f in ("dati/report/dati.md", "controlli/report/controlli.md", "fit/report/wc.md", "fit/report/jr.md",
              "ablazioni/report/jr.md", "attorno/report/wc.md", "bacini/report/wc.md", "monitor/index.html",
              "test/report/test.md"):
        assert (base / f).exists(), f
    assert list((base / "fit" / "figure").glob("*.png"))
    prima = {f: f.stat().st_mtime_ns for f in base.rglob("partenza_*.json")}
    esegui.main([str(tmp_path / "p.yaml"), "--prova", "--fasi", "fit"])                  # riprende, non rifa
    assert all(f.stat().st_mtime_ns == t for f, t in prima.items())
    with pytest.raises(SystemExit):
        esegui.main([str(tmp_path / "p.yaml"), "--prova", "--fasi", "test", "--conferma-test"])   # test una volta sola
