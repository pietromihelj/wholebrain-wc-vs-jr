# Whole-brain Wilson–Cowan vs Jansen–Rit (EEG a riposo)

Progetto d'esame di Computational Neuroscience. Domanda: **quali ingredienti servono a un modello di Wilson–Cowan (WC)
e a uno di Jansen–Rit (JR) per produrre un EEG a riposo realistico** (spettro, picco e sincronia tra elettrodi)?
Disegno dell'esperimento: `PIANO_REFACTORING.md`. Brief di partenza: `brief-claude-code-whole-brain-wc-jr.md`.

## Un solo comando

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt        # con GPU: envs/wholebrain.yml
.venv\Scripts\python -m pytest -q                              # controlli del codice
.venv\Scripts\python esegui.py --prova                         # tutta la pipeline in miniatura, dati finti
.venv\Scripts\python esegui.py                                 # la pipeline scritta in configs/pipeline.yaml
.venv\Scripts\python esegui.py --fasi fit ablazioni            # solo alcune fasi
.venv\Scripts\python esegui.py --fasi test --conferma-test     # una sola volta, alla fine
.venv\Scripts\python monitor.py --segui                        # come stanno andando gli esperimenti
```

Su Linux: stessi comandi con `.venv/bin/python`. Su Colab: `python prove/crea_colab.py`, caricare
`prove/colab_prova.py` ed eseguire `%run colab_prova.py`.

## Seguire gli esperimenti

Aprire `results/monitor.html` nel browser (si aggiorna da sola). La prima pagina mostra tutti gli esperimenti: a cosa
serve ciascuno, a che punto e', quanto manca, e se un'ablazione serve. Cliccando su uno si vedono tappa dell'imbuto,
curva dell'errore, dove arrivano le partenze, diario e figura contro i dati. Da terminale: `python monitor.py`.

## Il fit

Un solo metodo: imbuto di partenze con Levenberg-Marquardt (`src/fit/imbuto.py`). Ogni ottimizzazione finita viene
annotata: rilanciando si riprende. `ripetizioni` ripete l'imbuto con semi diversi (per sapere quanto oscilla il
risultato); `in_parallelo` lancia piu' fit insieme sulla GPU (misurare con `prove/prova_gpu.py`; su Linux si puo'
provare anche NVIDIA MPS). Motivi della scelta del metodo: `prove/README.md`.

`configs/pipeline.yaml` sceglie fasi, nodi, parametri e loro livelli, connettoma, imbuto, ripetizioni, fit in parallelo, ablazioni, iperparametri.
`configs/limiti.yaml` contiene gli intervalli dei parametri (**ancora provvisori, non presi dalla letteratura**).

## Fasi

| Fase | Cosa fa |
|---|---|
| `anatomia` | leadfield, centroidi, distanze da `fsaverage` |
| `dati` | pulizia di LEMON, misure per soggetto, divisione train / validazione / test |
| `controlli` | parte fasulla della sincronia, formula contro simulazione, letture del nodo, recupero su dati finti |
| `fit` | modello completo, ottimi, iperparametri in validazione |
| `ablazioni` | si toglie una componente, si rifà il fit, si confronta |
| `attorno` | si varia un parametro attorno all'ottimo, e qualche nuovo fit da lì |
| `bacini` (da chiedere) | partenze indipendenti senza selezione: quanto e' grande ogni bacino |
| `test` | modello migliore sui soggetti mai visti |

Ogni fase si può anche lanciare da sola: `python scripts/fit.py`.

## Codice

| Cartella | Contenuto |
|---|---|
| `src/modello/` | nodi WC e JR, parametri e livelli, rete con ritardi, stabilità, simulazione, leadfield |
| `src/misure/` | spettro, picco, sincronia corretta (uguali per dati e modello) |
| `src/dati/` | pulizia, estrazione, divisione, dati finti |
| `src/anatomia/` | connettoma (e versioni alterate), ritardi, leadfield |
| `src/fit/` | errore, limiti, Levenberg-Marquardt, Jacobiana, imbuto |
| `src/analisi/` | piano degli esperimenti, varianti, fit in parallelo, ablazioni, bacini, studio attorno, confronto coi dati |
| `src/figure/`, `src/utili/` | disegni; versioni, monitor, barre di avanzamento, log degli avvisi |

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
