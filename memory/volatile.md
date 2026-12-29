# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-29

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-29)
- `run_fino_5.sh` completato. Errore fit LEMON: JR 0,327, WC veloce 0,360, WC lento 0,438 (tetto 0,014); sincronia modello-dati r circa 0,08 (tetto 0,97). Provvisorio: formula non ancora controllata con la simulazione.
- Test veloci: 81 passati (2026-12-29).

## Esito `run_analisi.sh` (2026-12-29)
- Spettro: formula = simulazione nei tre punti (WC veloce non a rumore 3x). Errore dei modelli: soprattutto alfa (fattore 2,1-2,9) e gobba a 18-20 Hz.
- Sincronia: ampiezza mediana |imcoh| dati 0,054, JR 0,0009, WC 0,00001: i modelli non ne producono quasi; la correlazione tra mappe e formula-contro-simulazione su di essa dicono poco.
- Alfa/picco: JR di rete (indipendente dai ritardi), WC locale; tutti si spengono senza rumore.

## Fit per regione (2026-12-29, `src/regional.py`, `scripts/12_fit_regional.py`, torch/GPU)
- JR e WC con pipeline identica; parametri: G, guadagno, fondo + spinta, scala temporale, rumore per regione; errore = spettro + sincronia + penalita'. Punto fisso: continuazione pseudo-transiente (Newton da solo si incastrava in WC).
- Verifica sui SOGGETTI (70 per il fit, 70 fuori), tutti i 61 elettrodi. Mai separare gli elettrodi (decisione di Pietro). Le due meta' sono quasi identiche (tetto: spettro 1,09, mappa 0,97).
- Partenze su tutto l'intervallo (512 punti, il migliore stabile di 5 fasce di scala temporale): non esistono piu' WC veloce/lento.
- |imcoh| dei dati ha una distorsione da epoche finite; applicata anche al modello.
- `scripts/13_penalty_sweep.py` (5 penalita', JR e WC): **lo lancia Pietro**, stima 1-2 h. Provato solo in breve.

- Rilanciare uno script non perde nulla: `src/versions.py` mette i salvataggi precedenti in `results/versioni/<data_ora>_<script>/`. `13` inizia una serie nuova; `--resume` continua quella interrotta.

## Da tenere in `results/fit/`
- `lemon_jr`, `lemon_wc_E_wc_fast`, `lemon_wc_E_wc_slow`: servono allo script per regione.
- `penalita_jr`, `lemon_jr_regionale`, `lemon_jr_globale`, `sintetico_regionale`: superati (separazione sugli elettrodi), ma Pietro vuole tenerli.

## Prossimo (in ordine)
1. Leggere la serie, scegliere la penalita', confrontare JR e WC.
2. Stessi fit con connettoma/ritardi rimescolati (null): e' la domanda del progetto, non ancora nel codice.
3. Guardare i valori regionali (gradiente, posizione); controllo con simulazione non lineare.

## Decisioni di Pietro (2026-12-27)
tau_I/tau_E = 1 per ora (stime più avanti se il modello regge); JR accoppiato con S(y1-y2) in p; soglie QC z=3, 150 uV, min 30 epoche; coerenza immaginaria alfa; 20 surrogati.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/models.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
