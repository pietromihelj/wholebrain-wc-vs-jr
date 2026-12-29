# Fit JR per regione: lemon_jr_regionale

- 1500 passi, peso sincronia 1.0, penalita' 0.05, ritorni indietro per instabilita' 0, durata 0 min
- G 96.0; spinta 91-561; scala temporale 0.23-1.86; rumore 0.34-6.55
- canali tenuti fuori (12): F7, FC5, C3, CP1, P3, O1, AF3, F2, FT8, TP7, P5, PO3

spettro = di quante volte si sbaglia la potenza (1 = perfetto); sincronia_r = correlazione tra mappe (1 = perfetto);
sincronia_forza = forza media del modello divisa per quella dei dati (1 = giusta). Dati A contro dati B: vedi quadro_completo.
solo_stima = stessi numeri per un modello SENZA sincronia vera (resta solo la distorsione da epoche finite):
il modello spiega qualcosa della sincronia solo per la parte in cui supera queste colonne.

## partenza

| banda | spettro_fit | sincronia_r_fit | r_solo_stima_fit | sincronia_forza_fit | forza_solo_stima_fit | spettro_verifica | sincronia_r_verifica | r_solo_stima_verifica | sincronia_forza_verifica | forza_solo_stima_verifica |
|---|---|---|---|---|---|---|---|---|---|---|
| delta 2-3 | 1.79 | 0.53 | 0.53 | 0.60 | 0.60 | 1.55 | 0.58 | 0.58 | 0.61 | 0.61 |
| theta 4-7 | 1.77 | 0.55 | 0.55 | 0.59 | 0.59 | 1.71 | 0.60 | 0.60 | 0.60 | 0.60 |
| alfa 8-13 | 2.11 | 0.31 | 0.40 | 0.40 | 0.34 | 1.98 | 0.26 | 0.44 | 0.39 | 0.35 |
| beta 14-30 | 1.51 | 0.39 | 0.39 | 0.65 | 0.65 | 1.50 | 0.43 | 0.43 | 0.66 | 0.66 |
| tutto 2-30 | 1.70 | 0.46 | 0.46 | 0.56 | 0.54 | 1.64 | 0.46 | 0.50 | 0.57 | 0.55 |

## fine

| banda | spettro_fit | sincronia_r_fit | r_solo_stima_fit | sincronia_forza_fit | forza_solo_stima_fit | spettro_verifica | sincronia_r_verifica | r_solo_stima_verifica | sincronia_forza_verifica | forza_solo_stima_verifica |
|---|---|---|---|---|---|---|---|---|---|---|
| delta 2-3 | 1.31 | 0.62 | 0.55 | 0.83 | 0.60 | 1.28 | 0.57 | 0.59 | 0.77 | 0.62 |
| theta 4-7 | 1.29 | 0.63 | 0.51 | 0.83 | 0.60 | 1.27 | 0.55 | 0.62 | 0.81 | 0.62 |
| alfa 8-13 | 1.40 | 0.61 | 0.40 | 0.81 | 0.33 | 1.33 | 0.40 | 0.41 | 0.71 | 0.35 |
| beta 14-30 | 1.31 | 0.25 | 0.45 | 0.75 | 0.67 | 1.36 | 0.23 | 0.50 | 0.75 | 0.69 |
| tutto 2-30 | 1.33 | 0.63 | 0.50 | 0.78 | 0.55 | 1.34 | 0.43 | 0.55 | 0.75 | 0.57 |

