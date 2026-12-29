# Risultati — numeri e commento

**Ultimo aggiornamento:** 2026-12-29

Dati: LEMON a occhi chiusi, 140 soggetti, 61 canali, 2-30 Hz. Modello: 68 regioni, connettoma ENIGMA, ritardi a v = 5 m/s, leadfield.
"Errore di spettro" = fattore sulla potenza (1 = perfetto). "Mappa" = correlazione tra |coerenza immaginaria| del modello e dei dati
sulle coppie di canali. "Riferimento" = stesso modello SENZA sincronia vera (resta solo la distorsione dello stimatore).

## 1. Fit per regione, serie di penalità (risultato ATTUALE)
`scripts/13_penalty_sweep.py`: 70 soggetti per il fit, 70 di verifica, tutti i 61 canali; 5 partenze (una per fascia di scala temporale),
1500 passi; la tabella riporta il fit con errore più basso. 62 passaggi, 46 min. Report e figure: `results/fit/penalita_{jr,wc}/`.
Tetto (metà dati A contro metà B): spettro 1,09, mappa 0,97.

| penalità | JR spettro | WC spettro | JR alfa | WC alfa | JR forza sinc | WC forza sinc | JR mappa (rif.) | WC mappa (rif.) |
|---|---|---|---|---|---|---|---|---|
| 0,05 | **1,37** | 1,49 | **1,44** | 1,83 | 0,79 | 0,86 | 0,38 (0,39) | 0,34 (0,39) |
| 0,2 | 1,47 | **1,42** | 1,71 | 1,61 | 0,72 | 0,75 | 0,39 (0,42) | 0,13 (0,38) |
| 0,5 | 1,48 | 1,47 | 1,75 | **1,59** | 0,77 | 0,65 | 0,23 (0,43) | 0,22 (0,41) |
| 1 | 1,49 | 1,56 | 1,77 | 1,60 | 0,77 | 0,67 | 0,16 (0,43) | 0,33 (0,41) |
| 2 | 1,52 | 1,60 | 1,79 | 1,78 | 0,75 | 0,35 | 0,14 (0,43) | 0,42 (0,42) |

Spettro e alfa sono sui soggetti di verifica; forza, mappa: banda alfa, verifica (forza del riferimento 0,33-0,35).

Recupero sintetico (vero-stimato) e accordo tra partenze, da penalità 0,05 a 2:
| | JR spinta | JR scala | JR rumore | WC spinta | WC scala | WC rumore |
|---|---|---|---|---|---|---|
| recupero | 0,07→0,01 | 0,45→0,27 | 0,70→0,48 | 0,17→0,15 | 0,26→0,03 | 0,68→0,49 |
| accordo | 0,05-0,13 | 0,25-0,31 | 0,65-0,74 | 0,01-0,16 | 0,14-0,43 | 0,61-0,73 |
| \|r\| col gradiente | ≤0,10 | ≤0,13 | ≤0,17 | ≤0,28 | ≤0,26 | ≤0,08 |

**Commento**
- Ognuno alla sua penalità migliore: JR 1,37 (0,05), WC 1,42 (0,2). A 0,2 per entrambi vince WC: **non si può ancora dire che JR sia meglio**.
- La penalità è stata letta sulla verifica: non è una scelta del tutto indipendente.
- Errore di verifica ≈ errore di fit: vale per persone nuove, ma è un test facile (le due metà sono quasi identiche).
- Lo spettro resta lontano dal tetto (1,37-1,42 contro 1,09).
- **La mappa della sincronia non è spiegata da nessuno dei due**: mai sopra il riferimento. La forza invece arriva a 0,7-0,9.
- Valori regionali non interpretabili (recupero basso; si salva in parte il rumore). Nessun legame chiaro con l'anatomia. A Pietro la dipendenza dalla partenza va bene.
- 17 fit su 60 fermati prima (troppi ritorni indietro): 10 JR (fasce di partenza 0 e 4), 7 WC. I migliori a 0,05 e 0,2 sono completi.
- WC dipende di più dalla partenza (a 0,05 una sola fascia su 5 arriva al risultato buono, JR tre): possibile che WC sia ottimizzato peggio.
- Il migliore di JR è al bordo della griglia: provare 0,01 e 0,02 per entrambi.
- **Non ancora fatto:** connettoma/ritardi rimescolati (la domanda del progetto); controllo dei fit per regione con la simulazione non lineare.

## 2. Fit con parametri uguali ovunque (G, spinta, scala temporale; solo spettro, tutti i 140 soggetti)
| run | errore (loss) | metà non usata | G | spinta | scala | picco |
|---|---|---|---|---|---|---|
| JR | 0,327 | 0,337 | 154 | 315,70 | 0,93 | 9 Hz |
| WC veloce | 0,360 | 0,366 | 0,031 | 1,29 | 1,72 | 6 Hz |
| WC lento | 0,438 | 0,452 | 8,6 | 6,89 | 0,43 (al limite) | 2 Hz |

Tetto della loss 0,014. La spinta di JR è sul punto di Hopf del nodo singolo (315,7), al bordo della zona stabile: mai verificato se è un muro del codice.

Errore per banda (tra le due metà: 1,09-1,16) e mappa:
| banda | JR | WC veloce | WC lento | mappa JR / WCv / WCl |
|---|---|---|---|---|
| delta 2-3 | 1,75 | 1,75 | 1,65 | -0,06 / -0,02 / 0,17 |
| theta 4-7 | 1,76 | 1,85 | 1,72 | 0,01 / -0,08 / 0,20 |
| alfa 8-13 | 2,09 | 2,24 | 2,89 | 0,08 / 0,08 / 0,09 |
| beta 14-30 | 1,50 | 1,49 | 1,68 | 0,18 / 0,01 / 0,06 |

- Formula = simulazione non lineare per lo spettro nei tre punti (WC veloce non a rumore 3x).
- Alfa: JR nasce dalla rete (senza collegamento il picco va da 9,5 a 2 Hz; i ritardi non contano), WC dal nodo singolo; senza rumore si spengono tutti.
- Errore principale: alfa posteriore (a 10 Hz dati ~10, JR ~2) e gobba a 18-20 Hz mancante.
- Questo ha portato ai parametri per regione: con gli uguali ovunque il modello è troppo rigido.

## 3. Recupero sintetico dei fit comuni (10 prove, correlazione vero-stimato)
| run | G | spinta | scala |
|---|---|---|---|
| JR | 0,34 | 0,67 | 1,00 |
| WC lento | 1,00 | 1,00 | 1,00 |
| WC veloce | 0,50 | 0,76 | 0,90 |

Il modello vero ha loss minore dell'altro 10 volte su 10 in tutti i casi.

## 4. Cose superate o sbagliate, da non riusare
- [superato 2026-12-29] "I modelli producono 60-5000 volte meno sincronia dei dati": falso, |imcoh| dei dati ha una distorsione da epoche finite (~55-60% della forza); ora applicata anche al modello.
- [superato 2026-12-29] Verifica tenendo fuori 12 elettrodi (`lemon_jr_regionale`, `lemon_jr_globale`, `sintetico_regionale`): la separazione va sui soggetti.
- [superato 2026-12-29] Prima serie di penalità (`results/versioni/`): WC falliva per il calcolo del punto fisso (Newton incastrato), poi corretto.
