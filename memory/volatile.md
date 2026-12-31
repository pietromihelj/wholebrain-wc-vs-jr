# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-30

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-30)
Refactoring FATTO sul ramo `refactoring` (non unito a `main`). Comandi: `README.md`; mappa: `file.md`; disegno: `teorica.md` §2026-12-30 e `PIANO_REFACTORING.md`.
Provato solo qui su dati finti e reti di 6 regioni (32 test + `--prova`).

**Recupero su dati finti** (6 regioni, 5 canali, 140 sogg., 5 partenze, 1500 passi; i parametri veri danno punteggio 0,25):
- WC: migliore 2,1 (spettro fattore 1,07, forza sincronia 0,98, mappa -0,44); le altre 13-43, quasi senza sincronia.
- JR: migliore 69 (forza 1,0, mappa 0,75, spettro 1,30); 2 fit su 5 fermati per troppi ritorni (41).

**Confronto ricerca Sobol / evolutiva** (CMA-ES sui globali, poi Adam; circa 1500 valutazioni ciascuna, 5 partenze, un solo dataset finto):
- Migliore: WC 2,1 -> 1,53; JR 9,9 -> 5,5 (vero 0,25). Guadagno modesto, puo' essere in parte fortuna.
- Arresti (41 ritorni): uguali, WC 2/5 e JR 3/5 con entrambi; tutti i ritorni sono per instabilita'.
- Il JR Sobol qui (9,9) e' diverso dal 69 sopra: motivo non verificato.
- WC: mappa alfa negativa in quasi tutti i fit, mappa beta spesso alta; causa non verificata.
Prossimo tentativo proposto (non deciso): penalita' che cresce vicino all'instabilita', al posto del solo ritorno indietro.
La scelta e' `fit: ricerca:` in `configs/pipeline.yaml` (default `sobol`).

**Studio notturno 2026-12-30, ramo `ottimizzazione` (NON unito a main; decide Pietro). Dettagli: `prove/README.md`.**
- `fit: metodo: lm` (imbuto di partenze con Levenberg-Marquardt, `src/fit/imbuto.py`) arriva al livello dei parametri veri su 2 dataset finti; default resta `adam`.
- Penalita' di margine e fit a tappe non aiutano. Mappa alfa di WC = rumore sui finti (anche il vero e' negativo).
- Parametri non identificabili. Limiti: lm non gestisce beta `tipi`; a 68 regioni costa ore per fit (stima).

Quindi il fit dipende molto dalla partenza e il recupero NON e' ancora superato: prima dei dati veri va risolto (piu' partenze, partenze con sincronia, meno ritorni indietro).

## Prossimi passi (sull'altro PC)
1. `pip install -r requirements.txt`, `pytest`, `esegui.py --prova`.
2. Limiti in `configs/limiti.yaml`: sono PROVVISORI, vanno presi dalla letteratura.
3. Fase `dati` (estrazione da rifare: serve la parte reale), `controlli` (guardare il recupero), poi fit.

## Regole operative
I fit lunghi li lancia Pietro. Cambiato codice o scelte: alzare `versione`. Verifica sui SOGGETTI. WC e JR: pipeline identica. Il test si apre una volta.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/limiti.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
