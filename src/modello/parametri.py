"""Tutti i parametri addestrabili: valore, LIVELLO (quanti valori diversi) e trasformazione in valore fisico.

Livelli:
    G            "uno" | "zero"
    beta         "zero" | "uno" | "mittente_ricevente" | "tipi" | "connessione"
    spinta, scala_tempo, rumore      "uno" | "regione"
    costanti     "fisso" | "uno" | "regione"
Per regione: valore_i = centrale * exp(scostamento_i), scostamenti a media zero. Il centrale del rumore e' 1
(la scala generale e' assorbita dal guadagno).
beta "tipi": beta_ij = sum_ab r_ia T_ab s_jb, con r_i = tipo di chi riceve, s_j = tipo di chi manda (softmax con
temperatura); "indurisci" fissa ogni regione al suo tipo piu' forte.
"""
from __future__ import annotations

import math

import numpy as np
import torch

LIVELLI = dict(G=("uno", "zero"), beta=("zero", "uno", "mittente_ricevente", "tipi", "connessione"),
               spinta=("uno", "regione"), scala_tempo=("uno", "regione"), rumore=("uno", "regione"),
               costanti=("fisso", "uno", "regione"))
SD_REGIONI = dict(spinta=0.3, scala_tempo=0.2, rumore=0.5, costanti=0.2)     # scarto log "normale". PROPOSTA


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class Parametri:
    def __init__(self, nodo, Cn, livelli: dict, iniziali: dict, n_tipi: int = 4, seed: int = 69, device: str = "cpu"):
        """`nodo` = modulo nodo_wc o nodo_jr. `iniziali`: G, spinta, scala_tempo, beta, guadagno, fondo."""
        for k, v in livelli.items():
            if v not in LIVELLI[k]:
                raise ValueError(f"livello {v!r} non valido per {k}: {LIVELLI[k]}")
        self.nodo, self.livelli, self.device = nodo, {**{k: v[0] for k, v in LIVELLI.items()}, **livelli}, device
        Cn = np.asarray(Cn, float)
        self.n, self.n_tipi = Cn.shape[0], int(n_tipi)
        self.archi = torch.as_tensor(Cn > 0, device=device)
        self.duro = False
        # beta per connessione: un numero per ogni arco del connettoma; `posto` dice quale, per ogni coppia
        self.posto = torch.zeros((self.n, self.n), dtype=torch.long, device=device)
        self.posto[self.archi] = torch.arange(int(self.archi.sum()), device=device)
        rng = np.random.default_rng(seed)
        self.p: dict[str, torch.Tensor] = {}
        nuovo = self._nuovo
        if self.livelli["G"] == "uno":
            nuovo("log_G", math.log(max(iniziali["G"], 1e-6)))
        nuovo("log_spinta", math.log(iniziali["spinta"]))
        nuovo("log_scala_tempo", math.log(iniziali["scala_tempo"]))
        for k in ("spinta", "scala_tempo", "rumore"):
            if self.livelli[k] == "regione":
                nuovo(f"sc_{k}", np.zeros(self.n))
        if self.livelli["costanti"] != "fisso":
            for c, v in nodo.COSTANTI.items():
                nuovo(f"log_{c}", math.log(iniziali.get(c, v)))
                if self.livelli["costanti"] == "regione":
                    nuovo(f"sc_{c}", np.zeros(self.n))
        b0 = _logit(iniziali.get("beta", 0.2))
        modo = self.livelli["beta"]
        if modo == "uno":
            nuovo("beta", b0)
        elif modo == "mittente_ricevente":
            nuovo("beta", b0)
            nuovo("beta_ric", np.zeros(self.n))
            nuovo("beta_mit", np.zeros(self.n))
        elif modo == "tipi":
            # differenze casuali iniziali: con tipi identici il gradiente non avrebbe motivo di distinguerli
            K = self.n_tipi
            nuovo("beta_tabella", b0 + 0.5 * rng.standard_normal((K, K)))
            nuovo("beta_ric", 0.2 * rng.standard_normal((self.n, K)))
            nuovo("beta_mit", 0.2 * rng.standard_normal((self.n, K)))
        elif modo == "connessione":
            nuovo("beta", np.full(int(self.archi.sum()), b0))
        nuovo("log_guadagno2", 2 * math.log(iniziali["guadagno"]))
        nuovo("log_fondo", math.log(max(iniziali["fondo"], 1e-9)))

    def _nuovo(self, nome, valore):
        self.p[nome] = torch.tensor(np.asarray(valore, float), dtype=torch.float64, device=self.device, requires_grad=True)

    def tensori(self) -> list:
        return list(self.p.values())

    def liberi(self) -> dict:
        """Cio' che il fit muove. Fissati i tipi, le appartenenze restano ferme."""
        if not self.duro:
            return self.p
        return {k: v for k, v in self.p.items() if k not in ("beta_ric", "beta_mit")}

    # ---------------------------------------------------------------- valori fisici
    @property
    def tipo(self):
        return next(iter(self.p.values())).dtype

    def _regionale(self, chiave_log, chiave_sc):
        base = self.p[chiave_log] if chiave_log in self.p else torch.zeros((), dtype=self.tipo, device=self.device)
        if chiave_sc in self.p:
            x = self.p[chiave_sc]
            return torch.exp(base + x - x.mean())
        return torch.exp(base) * torch.ones(self.n, dtype=self.tipo, device=self.device)

    def appartenenze(self, chiave: str, temperatura: float):
        x = self.p[chiave]
        if self.duro:
            return torch.nn.functional.one_hot(x.argmax(1), self.n_tipi).to(self.tipo)
        return torch.softmax(x / temperatura, dim=1)

    def beta(self, temperatura: float = 1.0) -> torch.Tensor:
        n, modo = self.n, self.livelli["beta"]
        uno = torch.ones((n, n), dtype=self.tipo, device=self.device)
        if modo == "zero":
            return 0.0 * uno
        if modo == "uno":
            return torch.sigmoid(self.p["beta"]) * uno
        if modo == "mittente_ricevente":
            u, w = self.p["beta_ric"], self.p["beta_mit"]
            return torch.sigmoid(self.p["beta"] + (u - u.mean())[:, None] + (w - w.mean())[None, :])
        if modo == "tipi":
            r, s = self.appartenenze("beta_ric", temperatura), self.appartenenze("beta_mit", temperatura)
            return r @ torch.sigmoid(self.p["beta_tabella"]) @ s.T
        return torch.sigmoid(self.p["beta"])[self.posto] * self.archi

    def fisici(self, temperatura: float = 1.0) -> dict:
        zero = torch.zeros((), dtype=self.tipo, device=self.device)
        costanti = {}
        for c, v in self.nodo.COSTANTI.items():
            if self.livelli["costanti"] == "fisso":
                costanti[c] = torch.full((self.n,), v, dtype=self.tipo, device=self.device)
            else:
                costanti[c] = self._regionale(f"log_{c}", f"sc_{c}")
        return dict(G=torch.exp(self.p["log_G"]) if "log_G" in self.p else zero, beta=self.beta(temperatura),
                    spinta=self._regionale("log_spinta", "sc_spinta"),
                    scala_tempo=self._regionale("log_scala_tempo", "sc_scala_tempo"),
                    rumore=self._regionale("", "sc_rumore"), costanti=costanti)

    def indurisci(self):
        """Fissa le appartenenze ai tipi (dopo restano addestrabili tabella e tutto il resto)."""
        if self.livelli["beta"] == "tipi":
            self.duro = True

    def nettezza(self, temperatura: float) -> dict:
        """Quanto ogni regione ha scelto un tipo (1 = netta)."""
        if self.livelli["beta"] != "tipi":
            return {}
        with torch.no_grad():
            return {k: torch.softmax(self.p[k] / temperatura, 1).max(1).values.cpu().numpy() for k in ("beta_ric", "beta_mit")}

    def penalita_regioni(self) -> torch.Tensor:
        """Tira i valori di ogni regione verso il centrale."""
        termini = []
        for nome, x in self.p.items():
            if nome.startswith("sc_"):
                sd = SD_REGIONI.get(nome[3:], SD_REGIONI["costanti"])
                termini.append((((x - x.mean()) / sd) ** 2).mean())
        return sum(termini) / len(termini) if termini else torch.zeros((), dtype=torch.float64, device=self.device)

    def n_liberi(self) -> int:
        """Numero di parametri davvero liberi (serve ad AIC/BIC)."""
        n, K, modo = self.n, self.n_tipi, self.livelli["beta"]
        tot = 0
        for nome, x in self.p.items():
            if nome.startswith("beta"):
                continue
            tot += x.numel() - 1 if nome.startswith("sc_") else x.numel()
        beta = dict(zero=0, uno=1, mittente_ricevente=1 + 2 * (n - 1), tipi=K * K + 2 * n * (K - 1),
                    connessione=int(self.archi.sum()))[modo]
        return int(tot + beta)

    # ---------------------------------------------------------------- salvataggio
    def stato(self) -> dict:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.p.items()}

    def carica(self, stato: dict, duro: bool = False):
        with torch.no_grad():
            for k, v in self.p.items():
                v.copy_(torch.as_tensor(np.asarray(stato[k]), dtype=torch.float64, device=self.device))
        self.duro = duro
