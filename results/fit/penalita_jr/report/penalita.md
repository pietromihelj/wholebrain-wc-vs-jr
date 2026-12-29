# Prove sulla penalita' del fit per regione: jr

spettro/alfa = fattore di errore (1 = perfetto). sparsi = deviazione standard del logaritmo tra regioni.
accordo = correlazione dei valori regionali tra avvii diversi (1 = stessa soluzione). recupero = vero-stimato su dati finti.
gradiente, dietro_davanti = correlazione dei valori (primo avvio) con le due mappe anatomiche.

| quantita' | 0.05 | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| avvii | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
| spettro_fit | 1.33 | 1.44 | 1.46 | 1.47 | 1.51 |
| spettro_verifica | 1.33 | 1.45 | 1.45 | 1.45 | 1.47 |
| alfa_verifica | 1.36 | 1.71 | 1.73 | 1.71 | 1.71 |
| forza_sinc | 0.73 | 0.73 | 0.74 | 0.76 | 0.75 |
| forza_solo_stima | 0.35 | 0.35 | 0.35 | 0.35 | 0.35 |
| r_mappa | 0.54 | 0.35 | 0.11 | 0.08 | 0.10 |
| r_solo_stima | 0.45 | 0.46 | 0.47 | 0.47 | 0.46 |
| sparsi_drive | 0.44 | 0.09 | 0.07 | 0.05 | 0.04 |
| accordo_drive | 0.20 | 0.94 | 1.00 | 1.00 | 0.97 |
| recupero_drive | 0.36 | 0.27 | 0.19 | 0.12 | 0.08 |
| gradiente_drive | 0.01 | 0.03 | 0.07 | 0.07 | 0.05 |
| dietro_davanti_drive | 0.10 | 0.12 | 0.15 | 0.15 | 0.14 |
| sparsi_time_scale | 0.40 | 0.19 | 0.10 | 0.06 | 0.04 |
| accordo_time_scale | 0.38 | 0.78 | 1.00 | 1.00 | 0.95 |
| recupero_time_scale | 0.46 | 0.35 | 0.30 | 0.27 | 0.25 |
| gradiente_time_scale | -0.07 | 0.01 | -0.05 | -0.09 | -0.11 |
| dietro_davanti_time_scale | -0.09 | -0.19 | -0.18 | -0.16 | -0.11 |
| sparsi_sigma | 0.74 | 0.51 | 0.37 | 0.29 | 0.20 |
| accordo_sigma | 0.74 | 0.95 | 1.00 | 1.00 | 0.95 |
| recupero_sigma | 0.71 | 0.63 | 0.57 | 0.53 | 0.49 |
| gradiente_sigma | 0.01 | -0.04 | -0.09 | -0.12 | -0.19 |
| dietro_davanti_sigma | 0.08 | -0.04 | -0.07 | -0.10 | -0.15 |
