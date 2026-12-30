# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-30

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-29)
Numeri e commento: **`risultati.md`**. Codice: `file.md`.
- Serie di penalità JR e WC completata (verifica sui soggetti). JR 1,37 (pen. 0,05), WC 1,42 (pen. 0,2); mappa della sincronia non spiegata da nessuno.
- Verifica sui SOGGETTI, mai sugli elettrodi (decisione di Pietro). WC e JR: pipeline identica.
- I fit lunghi li lancia Pietro. Rilanciare uno script non perde nulla (`results/versioni/`).

## Prossimo (deciso il 2026-12-30; codice scritto, NON ancora provato per intero)
**Chiudere la domanda 1: il modello può riprodurre spettro e mappa della sincronia insieme?** Perché e come leggerlo: `teorica.md` §2026-12-30.
- Tre fit: solo spettro / spettro + mappa / solo mappa. WC e JR, dati finti e veri, stesse 5 partenze e stessi passi (~60 fit, meno di un'ora stimata).
- Velocità (5 m/s) e connettoma fissi. Dati finti: mappa chiaramente diversa dal riferimento senza sincronia, con rumore di misura simile ai dati.
- Codice pronto: `python scripts/14_capacity.py` (con `--resume` continua) -> `results/fit/capacita_<modello>/`; penalità 0,05 per entrambi (proposta mia). I 5 test di `test_regional.py` passano; la prova breve dello script è stata interrotta (fretta di Pietro): al primo lancio controllare che arrivi in fondo.
- Dopo: predizione (fit solo spettro) e anatomia (rete rimescolata, rifittata). Penalità 0,01/0,02 e null restano in coda.

## Decisioni di Pietro (2026-12-27)
tau_I/tau_E = 1 per ora (stime più avanti se il modello regge); JR accoppiato con S(y1-y2) in p; soglie QC z=3, 150 uV, min 30 epoche; coerenza immaginaria alfa; 20 surrogati.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/models.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
