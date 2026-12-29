# Prove sulla penalita' del fit per regione: jr

spettro/alfa = fattore di errore (1 = perfetto). sparsi = deviazione standard del logaritmo tra regioni.
spettro e sincronia: fit migliore. accordo = correlazione dei valori regionali tra partenze diverse (1 = stessa soluzione). recupero = vero-stimato su dati finti.
gradiente, dietro_davanti = correlazione dei valori (fit migliore) con le due mappe anatomiche.

| quantita' | 0.05 | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| avvii | 5.00 | 5.00 | 5.00 | 5.00 | 5.00 |
| spettro_fit | 1.35 | 1.44 | 1.45 | 1.47 | 1.50 |
| spettro_verifica | 1.37 | 1.47 | 1.48 | 1.49 | 1.52 |
| alfa_verifica | 1.44 | 1.71 | 1.75 | 1.77 | 1.79 |
| spettro_tetto | 1.09 | 1.09 | 1.09 | 1.09 | 1.09 |
| r_tetto | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| forza_sinc | 0.79 | 0.72 | 0.77 | 0.77 | 0.75 |
| forza_solo_stima | 0.34 | 0.33 | 0.33 | 0.33 | 0.34 |
| r_mappa | 0.38 | 0.39 | 0.23 | 0.16 | 0.14 |
| r_solo_stima | 0.39 | 0.42 | 0.43 | 0.43 | 0.43 |
| sparsi_drive | 0.25 | 0.05 | 0.05 | 0.04 | 0.03 |
| accordo_drive | 0.13 | 0.05 | 0.09 | 0.10 | 0.10 |
| recupero_drive | 0.07 | 0.06 | 0.04 | 0.02 | 0.01 |
| gradiente_drive | 0.09 | 0.03 | 0.10 | 0.08 | 0.04 |
| dietro_davanti_drive | 0.19 | 0.12 | 0.18 | 0.16 | 0.14 |
| sparsi_time_scale | 0.24 | 0.09 | 0.06 | 0.04 | 0.02 |
| accordo_time_scale | 0.31 | 0.25 | 0.29 | 0.30 | 0.28 |
| recupero_time_scale | 0.45 | 0.36 | 0.31 | 0.29 | 0.27 |
| gradiente_time_scale | -0.10 | -0.09 | -0.07 | -0.11 | -0.13 |
| dietro_davanti_time_scale | -0.17 | -0.25 | -0.20 | -0.17 | -0.13 |
| sparsi_sigma | 0.43 | 0.32 | 0.25 | 0.19 | 0.15 |
| accordo_sigma | 0.65 | 0.67 | 0.71 | 0.71 | 0.74 |
| recupero_sigma | 0.70 | 0.62 | 0.56 | 0.52 | 0.48 |
| gradiente_sigma | 0.09 | -0.00 | -0.07 | -0.10 | -0.17 |
| dietro_davanti_sigma | 0.08 | -0.01 | -0.04 | -0.07 | -0.10 |
