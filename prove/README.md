# Studio dell'ottimizzazione (notte 2026-12-30)

Solo dati finti, reti di 6 e 16 regioni. Sono prove sul CODICE, nessuna conclusione scientifica.
`errore` = spettro/tetto + sincronia/tetto; i parametri veri danno circa 0,25 (train) e 0,6 (validazione).

| Script | Cosa fa |
|---|---|
| `bacino.py nodo` | linee casuali attorno al vero; Adam e LM da partenze disturbate |
| `multi.py nodo N` | N partenze a imbuto con LM, con e senza lisciatura |
| `verifica.py nodo seme` | imbuto integrato (`src/fit/imbuto.py`) su un dataset nuovo |
| `base.py nodo seme` | metodo precedente (Sobol + Adam) sugli stessi dati |
| `ridotto.py nodo seme regioni canali` | imbuto a budget ridotto |
| `vero.py` | metriche dei parametri veri e costo a grandezza reale |

## Risultati
- Paesaggio: a 0,1 dal vero l'errore passa da 0,26 a oltre 100; 25-40% di una linea casuale e' instabile; 1-4 minimi locali per linea.
- Bacino: da disturbo 0,05 LM torna vicino al vero in 3 casi su 4, Adam in 0 su 4; da 0,6 nessuno dei due.
- Penalita' vicino all'instabilita' e fit a tappe: nessun miglioramento.
- Imbuto LM completo (200 partenze), errore train migliore: seme 71 WC 0,42 / JR 0,29; seme 81 WC 0,32 / JR 0,28.
  Metodo precedente in validazione: seme 81 WC 3,9 / JR 1,05 (imbuto: 0,63 / 0,69; vero 0,57 / 0,63). Costa circa 4 volte di piu'.
- Budget ridotto (40 partenze): al livello del vero in 4 casi su 6 (falliti: JR seme 71, 6 regioni; WC 16 regioni).
- La mappa alfa di WC e' rumore su questi dati: anche i parametri veri danno da -0,4 a -0,6.
- Parametri NON identificabili: errori al livello del vero con G da 0,5 a 3,7 e beta da 0,00001 a 0,3.
- Costo a 68 regioni, 61 canali: 0,02-0,03 s per calcolo, Jacobiana circa 6 s. Stima (non misurata) per un fit:
  fino a 5 ore a budget ridotto, 15 ore completo, su questa CPU.
