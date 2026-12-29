# Prove sulla penalita' del fit per regione: wc

spettro/alfa = fattore di errore (1 = perfetto). sparsi = deviazione standard del logaritmo tra regioni.
spettro e sincronia: fit migliore. accordo = correlazione dei valori regionali tra partenze diverse (1 = stessa soluzione). recupero = vero-stimato su dati finti.
gradiente, dietro_davanti = correlazione dei valori (fit migliore) con le due mappe anatomiche.

| quantita' | 0.05 | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| avvii | 5.00 | 5.00 | 5.00 | 5.00 | 5.00 |
| spettro_fit | 1.47 | 1.38 | 1.45 | 1.52 | 1.58 |
| spettro_verifica | 1.49 | 1.42 | 1.47 | 1.56 | 1.60 |
| alfa_verifica | 1.83 | 1.61 | 1.59 | 1.60 | 1.78 |
| spettro_tetto | 1.09 | 1.09 | 1.09 | 1.09 | 1.09 |
| r_tetto | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| forza_sinc | 0.86 | 0.75 | 0.65 | 0.67 | 0.35 |
| forza_solo_stima | 0.33 | 0.33 | 0.34 | 0.35 | 0.35 |
| r_mappa | 0.34 | 0.13 | 0.22 | 0.33 | 0.42 |
| r_solo_stima | 0.39 | 0.38 | 0.41 | 0.41 | 0.42 |
| sparsi_drive | 0.13 | 0.11 | 0.08 | 0.07 | 0.05 |
| accordo_drive | 0.07 | 0.06 | 0.07 | 0.01 | 0.16 |
| recupero_drive | 0.17 | 0.16 | 0.16 | 0.13 | 0.15 |
| gradiente_drive | 0.08 | 0.28 | 0.02 | 0.05 | -0.17 |
| dietro_davanti_drive | 0.11 | 0.20 | -0.03 | -0.09 | -0.18 |
| sparsi_time_scale | 0.19 | 0.10 | 0.07 | 0.05 | 0.03 |
| accordo_time_scale | 0.43 | 0.24 | 0.31 | 0.14 | 0.31 |
| recupero_time_scale | 0.26 | 0.14 | 0.14 | 0.13 | 0.03 |
| gradiente_time_scale | -0.26 | -0.06 | -0.04 | 0.06 | -0.09 |
| dietro_davanti_time_scale | -0.30 | -0.05 | -0.13 | 0.00 | -0.10 |
| sparsi_sigma | 0.62 | 0.51 | 0.38 | 0.29 | 0.21 |
| accordo_sigma | 0.71 | 0.68 | 0.61 | 0.62 | 0.73 |
| recupero_sigma | 0.68 | 0.60 | 0.55 | 0.52 | 0.49 |
| gradiente_sigma | -0.06 | -0.08 | -0.00 | -0.01 | -0.02 |
| dietro_davanti_sigma | -0.03 | -0.02 | -0.05 | -0.06 | -0.06 |
