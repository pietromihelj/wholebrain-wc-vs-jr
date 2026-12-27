# Whole-brain Wilson–Cowan vs Jansen–Rit (EEG a riposo)

Progetto d'esame di Computational Neuroscience. Domanda: **quali proprietà dell'EEG a riposo richiedono la specifica
rete anatomica, e la risposta cambia tra Wilson–Cowan (WC) e Jansen–Rit (JR)?** Brief completo:
`brief-claude-code-whole-brain-wc-jr.md`. Memoria di progetto (decisioni, risultati, mappa del codice): `memory/`.

## Pipeline in una riga
connettoma template (68 regioni DK) + ritardi `D/v` → rete di nodi WC o JR → leadfield (+ guadagno, fondo) → log-spettro
per canale → fit su LEMON (occhi chiusi, giovani) → null/ablazioni → diagnosi del regime e dell'origine dell'alfa.

## Cosa c'è (`src/`)
| Modulo | Categoria | Contenuto |
|---|---|---|
| `anatomy.py`, `synthetic.py` | anatomia | etichette, leadfield, distanze, normalizzazione; anatomia finta per i test |
| `nodes.py` | dinamica | nodo singolo WC e JR: punti fissi, modi, spettro lineare, simulazione |
| `network.py`, `linear_spectra.py`, `simulate.py` | dinamica | rete con ritardi: punto fisso, cross-spettro analitico, simulazione non lineare |
| `observation.py` | osservazione | leadfield, guadagno globale, fondo, riferimento medio |
| `features.py`, `lemon.py` | dati | PSD, coerenza immaginaria, dwPLI; preprocessing LEMON |
| `fitting.py` | fit | loss sul log-spettro, ciclo interno guadagno/fondo, recovery, split-half |
| `nulls.py`, `diagnostics.py` | controlli | surrogati, ritardi rimescolati, gradiente; stabilità con ritardi (Nyquist), regime |

Le tre categorie (anatomia / dinamica / osservazione) non vanno confuse in nomi, config e figure (brief sez. 4).

## Come si lancia
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows; su Linux: .venv/bin/python
.venv/Scripts/python -m pytest -q -m "not slow"             # test veloci
.venv/Scripts/python -m pytest -q                           # tutti (alcuni minuti)
.venv/Scripts/python scripts/03_synthetic_pipeline.py       # pipeline sintetica end-to-end
.venv/Scripts/python scripts/04_nulls_synthetic.py          # protocollo dei null su dati sintetici
```
Dopo l'estrazione LEMON (`05`): `06_fit_baseline.py --source lemon`, `07_make_figures.py <run>`,
`08_recovery.py` (recupero dei parametri), `09_alpha_origin.py <run>` (alfa dal nodo o dalla rete).

Dati veri (LEMON, ENIGMA, fsaverage) non sono nel repo: vedi `memory/teorica.md` e `scripts/00_build_anatomy.py`.

## Stato
Codice completo fino a Milestone 2 e impalcatura fino a 7 **verificata solo su dati sintetici**. Nessun fit su
dati veri è stato fatto. Decisioni ancora aperte: `memory/volatile.md`.
