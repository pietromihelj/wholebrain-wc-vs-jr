# Memoria applicativa — mappa del codice

**Ultimo aggiornamento:** 2026-12-31

> Cosa c'e', dove, come si collega. Comandi e fasi: `README.md`. Perche' delle scelte: `teorica.md` §2026-12-30.

## Ingresso
`esegui.py configs/pipeline.yaml [--prova] [--fasi ...]` -> `scripts/{anatomia,dati,controlli,fit,ablazioni,attorno,bacini,test_finale}.py`, ognuno con `esegui(ctx)`.
`configs/pipeline.yaml` (tutte le scelte; sezione `prova` = miniatura), `configs/limiti.yaml` (intervalli PROVVISORI e intervalli di esplorazione).

## Moduli (`src/`)
| Modulo | Cosa fa |
|---|---|
| `modello/nodo_wc.py`, `nodo_jr.py` | tutte le equazioni del nodo: residuo, jacobiana, linearizzazione, blocchi locali, simulazione, lettura |
| `modello/parametri.py` | parametri, livelli (anche i 5 di beta), valori fisici, penalita' tra regioni, conteggio per AIC/BIC |
| `modello/rete.py` | punto fisso con gradiente, spettro agli elettrodi (formula), misure come le vede lo stimatore, stabilita' |
| `modello/{stabilita,simulazione,osservazione}.py` | Nyquist con ritardi; Heun non lineare; leadfield + guadagno + fondo |
| `misure/{spettro,sincronia,picco}.py` | uguali per dati e modello |
| `dati/{pulizia,estrazione,divisione,finti}.py` | LEMON; file misure (con parte reale); train/validazione/test; dati finti con verita' |
| `anatomia/{connettoma,ritardi,carica,leadfield}.py` | log/lineare, rimescolato, distanza; anatomia vera o finta |
| `fit/{errore,limiti,lm,jacobiana,imbuto}.py` | errore/tetto; penalita' morbida; Levenberg-Marquardt; Jacobiana a lotti; imbuto di partenze (unico metodo), con ripresa |
| `modello/algebra.py` | sistemi lineari a lotti (`linalg.solve`; su GPU libreria cuSOLVER) |
| `analisi/{piano,esperimento,parallelo,lavoro,ablazioni,bacini,attorno,confronto}.py` | piano degli esperimenti e loro scopo; una VARIANTE = imbuto per ripetizione + valutazione; piu' fit in processi separati |
| `utili/monitor.py`, `monitor.py` | avanzamento globale e per esperimento (`results/monitor.html`, o da terminale) |
| `prove/{crea_colab,prova_gpu}.py` | prova su Colab / GPU |
| `figure/`, `utili/{contesto,esecuzioni,progresso,log}.py` | disegni; config, versioni, barre, avvisi |

## Convenzioni
- Aggiungere un ingrediente: equazioni in `modello/nodo_*.py`, parametro in `modello/parametri.py`, ablazione in `analisi/ablazioni.py` (CATALOGO), scelta in `pipeline.yaml`; test in `tests/`.
- Versioni: cartella = nome + impronta delle scelte + `versione`; codice cambiato con stessa versione = stop.
- `tests/riferimento_modello_vecchio.npz`: numeri del modello precedente (beta = 0 deve riprodurli).
- Lingua di codice e memoria: italiano. Ogni controllo ha la sua figura.
- Codice precedente: etichetta git `prima-del-refactoring`; risultati vecchi in `results/archivio/`.

## Dati (non versionati)
`data/raw/lemon/` (BIDS, BrainVision; si usa `events.tsv`, non il `.vmrk`), `data/external/enigma/{sc_ctx.npy,sc_ctx_labels.txt}`, `data/external/anatomy/` (la crea la fase `anatomia`), `configs/lemon_subjects_young.txt` (143 giovani).

## Ambiente
Requisiti per l'ambiente comune con gli altri progetti di Pietro: `memory/ambiente.md`.
