# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-29

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-29)
- `run_fino_5.sh` completato. Errore fit LEMON: JR 0,327, WC veloce 0,360, WC lento 0,438 (tetto 0,014); sincronia modello-dati r circa 0,08 (tetto 0,97). Provvisorio: formula non ancora controllata con la simulazione.
- Test veloci: 81 passati (2026-12-29).

## Prossimo (in ordine)
1. `bash scripts/run_analisi.sh`: formula contro simulazione (`10`), figure (`07`), quadro per banda (`11`), origine dell'alfa (`09`). Non ancora lanciato.
2. Controllare il drive di JR (315,696, quasi la Hopf del nodo isolato 315,7): possibile muro creato dal codice, non verificato.
3. Null completi (20 surrogati) di notte: stima non misurata 15-20 h o piu' per modello. Poi EEG di WC da `E-I`.

## Decisioni di Pietro (2026-12-27)
tau_I/tau_E = 1 per ora (stime più avanti se il modello regge); JR accoppiato con S(y1-y2) in p; soglie QC z=3, 150 uV, min 30 epoche; coerenza immaginaria alfa; 20 surrogati.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/models.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
