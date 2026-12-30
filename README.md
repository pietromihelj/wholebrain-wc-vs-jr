# Whole-brain Wilson–Cowan vs Jansen–Rit (EEG a riposo)

Progetto d'esame di Computational Neuroscience. Domanda: **quali ingredienti servono a un modello di Wilson–Cowan (WC)
e a uno di Jansen–Rit (JR) per produrre un EEG a riposo realistico** (spettro, picco e sincronia tra elettrodi)?
Disegno dell'esperimento: `PIANO_REFACTORING.md`. Brief di partenza: `brief-claude-code-whole-brain-wc-jr.md`.

## Un solo comando

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt        # con GPU: envs/wholebrain.yml
.venv\Scripts\python -m pytest -q                              # controlli del codice (circa 2 minuti)
.venv\Scripts\python esegui.py --prova                         # tutta la pipeline in miniatura, dati finti
.venv\Scripts\python esegui.py                                 # la pipeline scritta in configs/pipeline.yaml
.venv\Scripts\python esegui.py --fasi fit ablazioni            # solo alcune fasi
.venv\Scripts\python esegui.py --fasi test --conferma-test     # una sola volta, alla fine
```

`configs/pipeline.yaml` sceglie fasi, nodi, parametri e loro livelli, connettoma, partenze (metodo di ricerca: `sobol` o `evolutiva`), ablazioni, iperparametri.
`configs/limiti.yaml` contiene gli intervalli dei parametri (**ancora provvisori, non presi dalla letteratura**).

## Fasi

| Fase | Cosa fa |
|---|---|
| `anatomia` | leadfield, centroidi, distanze da `fsaverage` |
| `dati` | pulizia di LEMON, misure per soggetto, divisione train / validazione / test |
| `controlli` | parte fasulla della sincronia, formula contro simulazione, letture del nodo, recupero su dati finti |
| `fit` | modello completo da molte partenze, ottimi e bacini, iperparametri in validazione |
| `ablazioni` | si toglie una componente, si rifà il fit, si confronta |
| `attorno` | si varia un parametro attorno all'ottimo, e qualche nuovo fit da lì |
| `test` | modello migliore sui soggetti mai visti |

Ogni fase si può anche lanciare da sola: `python scripts/fit.py`.

## Codice

| Cartella | Contenuto |
|---|---|
| `src/modello/` | nodi WC e JR, parametri e livelli, rete con ritardi, stabilità, simulazione, leadfield |
| `src/misure/` | spettro, picco, sincronia corretta (uguali per dati e modello) |
| `src/dati/` | pulizia, estrazione, divisione, dati finti |
| `src/anatomia/` | connettoma (e versioni alterate), ritardi, leadfield |
| `src/fit/` | errore, limiti, partenze, ricerca evolutiva, ottimizzatore |
| `src/analisi/` | varianti del modello, ablazioni, bacini, studio attorno, confronto coi dati |
| `src/figure/`, `src/utili/` | disegni; versioni, barre di avanzamento, log degli avvisi |

## Risultati

`results/esecuzioni/<nome>_<sigla delle scelte>_v<versione>/`, con una riga per esecuzione in `results/registro.csv`.
Stesse scelte e stessa `versione`: si riprende. Scelta diversa o `versione` aumentata: cartella nuova. Codice o dati
cambiati con la stessa versione: la pipeline si ferma e chiede di aumentarla. `results/archivio/` contiene i risultati
del codice precedente, che resta recuperabile dall'etichetta git `prima-del-refactoring`.

## Dati

LEMON, ENIGMA e `fsaverage` non sono nel repo. Servono `data/raw/lemon/` (una cartella per soggetto),
`data/external/enigma/sc_ctx.npy` e `sc_ctx_labels.txt`.

## Stato

Il codice è provato **solo su dati finti e reti piccole**. Nessun risultato scientifico.
