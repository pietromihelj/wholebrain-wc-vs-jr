# Fit JR per regione: sintetico_regionale

- 1500 passi, peso sincronia 1.0, penalita' 0.05, ritorni indietro per instabilita' 0, durata 0 min
- G 154.1; spinta 273-344; scala temporale 0.80-1.03; rumore 0.71-1.34
- canali tenuti fuori (12): F7, FC5, C3, CP1, P3, O1, AF3, F2, FT8, TP7, P5, PO3

spettro = di quante volte si sbaglia la potenza (1 = perfetto); sincronia_r = correlazione tra mappe (1 = perfetto);
sincronia_forza = forza media del modello divisa per quella dei dati (1 = giusta). Dati A contro dati B: vedi quadro_completo.
solo_stima = stessi numeri per un modello SENZA sincronia vera (resta solo la distorsione da epoche finite):
il modello spiega qualcosa della sincronia solo per la parte in cui supera queste colonne.

## partenza

| banda | spettro_fit | sincronia_r_fit | r_solo_stima_fit | sincronia_forza_fit | forza_solo_stima_fit | spettro_verifica | sincronia_r_verifica | r_solo_stima_verifica | sincronia_forza_verifica | forza_solo_stima_verifica |
|---|---|---|---|---|---|---|---|---|---|---|
| delta 2-3 | 1.06 | 1.00 | 1.00 | 1.00 | 1.00 | 1.07 | 1.00 | 1.00 | 1.00 | 1.00 |
| theta 4-7 | 1.10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.15 | 1.00 | 1.00 | 1.00 | 1.00 |
| alfa 8-13 | 1.12 | 0.97 | 0.59 | 0.92 | 0.79 | 1.14 | 0.99 | 0.70 | 0.94 | 0.83 |
| beta 14-30 | 1.06 | 1.00 | 1.00 | 1.00 | 1.00 | 1.07 | 1.00 | 1.00 | 1.00 | 1.00 |
| tutto 2-30 | 1.08 | 0.98 | 0.90 | 0.98 | 0.95 | 1.10 | 0.99 | 0.94 | 0.99 | 0.96 |

## fine

| banda | spettro_fit | sincronia_r_fit | r_solo_stima_fit | sincronia_forza_fit | forza_solo_stima_fit | spettro_verifica | sincronia_r_verifica | r_solo_stima_verifica | sincronia_forza_verifica | forza_solo_stima_verifica |
|---|---|---|---|---|---|---|---|---|---|---|
| delta 2-3 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 |
| theta 4-7 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 |
| alfa 8-13 | 1.02 | 1.00 | 0.59 | 1.01 | 0.78 | 1.01 | 1.00 | 0.70 | 1.01 | 0.83 |
| beta 14-30 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| tutto 2-30 | 1.01 | 1.00 | 0.90 | 1.00 | 0.95 | 1.01 | 1.00 | 0.94 | 1.00 | 0.96 |

## Recupero (dati finti senza rumore)

| parametro | correlazione vero-stimato tra regioni |
|---|---|
| drive | 0.58 |
| time_scale | 0.78 |
| sigma | 0.86 |
