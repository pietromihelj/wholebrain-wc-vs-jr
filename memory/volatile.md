# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-29

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-29)
Numeri e commento: **`risultati.md`**. Codice: `file.md`.
- Serie di penalità JR e WC completata (verifica sui soggetti). JR 1,37 (pen. 0,05), WC 1,42 (pen. 0,2); mappa della sincronia non spiegata da nessuno.
- Verifica sui SOGGETTI, mai sugli elettrodi (decisione di Pietro). WC e JR: pipeline identica.
- I fit lunghi li lancia Pietro. Rilanciare uno script non perde nulla (`results/versioni/`).

## Prossimo (proposto, in ordine)
1. Penalità 0,01 e 0,02 per JR e WC (proposto, Pietro non ha ancora risposto).
2. Stessi fit con connettoma/ritardi rimescolati (null): è la domanda del progetto, non ancora nel codice.
3. Più partenze per WC; fit fermati prima; controllo con simulazione non lineare.

## Decisioni di Pietro (2026-12-27)
tau_I/tau_E = 1 per ora (stime più avanti se il modello regge); JR accoppiato con S(y1-y2) in p; soglie QC z=3, 150 uV, min 30 epoche; coerenza immaginaria alfa; 20 surrogati.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/models.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
