# Prove sul metodo di fit

Solo dati finti: sono prove sul CODICE, nessuna conclusione scientifica.
`errore` = spettro/tetto + sincronia/tetto; i parametri veri danno circa 0,25 (train) e 0,6 (validazione).

| File | Cosa fa |
|---|---|
| `crea_colab.py` | impacchetta il progetto in `colab_prova.py`, il file unico da lanciare su Colab |
| `prova_gpu.py` | controlli sulla GPU: Jacobiana, solutori, velocita', uno contro due fit |

## Perche' Levenberg-Marquardt a imbuto, semplice (decisioni del 2026-12-30/31)

**Contro la discesa del gradiente (Adam), 6 regioni, validazione, seme 81:**

| Nodo | Parametri veri | Imbuto LM | Sobol + Adam |
|---|---|---|---|
| WC | 0,57 | 0,63 | 3,9 |
| JR | 0,63 | 0,69 | 1,05 |

Da un disturbo di 0,05 attorno al vero: LM torna in 3 casi su 4, Adam in 0 su 4. Provati e scartati: ricerca
evolutiva (guadagno modesto), penalita' vicino all'instabilita' e fit a tappe (nessun miglioramento).

**Contro le accelerazioni (Broyden, geodetica), 68 regioni, Tesla T4, 6 partenze, 45 s ciascuna.**
Media geometrica dell'errore finale rispetto al migliore sulla stessa partenza (1 = sempre il migliore):

| Variante | s per passo | tutte | senza la partenza 2 |
|---|---|---|---|
| Jacobiana a ogni passo | 1,25 | 2,54 | 1,21 |
| idem + geodetica | 1,55 | 1,53 | 1,67 |
| Broyden, ricalcolo ogni 3 | 0,69 | 2,68 | 1,37 |
| ogni 3 + geodetica | 0,85 | 2,94 | 1,54 |
| ogni 5 + geodetica | 0,69 | 2,57 | 1,59 |
| ogni 10 + geodetica | 0,59 | 3,65 | 1,89 |

Togliendo una sola partenza la classifica si ribalta: nessuna variante e' dimostrata migliore, Broyden fa piu'
passi ma peggiori a parita' di tempo. **Resta la versione semplice.**

## Altri risultati
- Paesaggio ripido: a 0,1 dal vero l'errore passa da 0,26 a oltre 100; 25-40% di una linea casuale e' instabile.
- A 68 regioni una partenza a caso arriva a circa 0,85 in 45 s; altre restano bloccate a 200-230: servono molte partenze.
- Parametri NON identificabili: errori al livello del vero con G da 0,5 a 3,7 e beta da 0,00001 a 0,3.
- La mappa alfa di WC e' rumore sui dati finti: anche i parametri veri danno valori intorno a zero o negativi.
- Singola contro doppia precisione sulla Jacobiana a 68 regioni: scarto 8e-6 (WC), 4e-5 (JR).
- L'imbuto completo a 68 regioni non e' ancora stato eseguito.
