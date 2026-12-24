# Nodo singolo: WC vs JR

## Regimi per intervallo di drive

| modello | drive_da | drive_a | regime |
| --- | --- | --- | --- |
| WC | 0.0 | 1.2 | nodo stabile (nessuna oscillazione) |
| WC | 1.3 | 4.9 | fuoco stabile (risonanza rumorosa) |
| WC | 5.0 | 6.8 | ciclo limite |
| WC | 6.9 | 6.9 | bistabile: punto fisso stabile + ciclo limite |
| WC | 7.0 | 8.0 | nodo stabile (nessuna oscillazione) |
| JR | 0.0 | 80.0 | bistabile: due attrattori stabili |
| JR | 90.0 | 110.0 | bistabile: punto fisso stabile + ciclo limite |
| JR | 120.0 | 310.0 | ciclo limite |
| JR | 320.0 | 700.0 | fuoco stabile (risonanza rumorosa) |

## Punti di Hopf (ramo ad alta attivita')

| modello | drive | freq_hz_k1 | verso |
| --- | --- | --- | --- |
| WC | 4.971 | 70.78 | stabile -> instabile (aumentando il drive) |
| JR | 89.829 | 10.38 | stabile -> instabile (aumentando il drive) |
| JR | 315.696 | 11.16 | instabile -> stabile |

## Scala temporale necessaria per alfa / gamma

| modello | drive | stabile | freq_hz_k1 | smorzamento | k_per_10Hz | k_8_13Hz | k_30_80Hz | tau_E_eff_ms_per_10Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WC | 1.5 | True | 23.02 | 0.04 | 0.434 | 0.35-0.56 | 1.30-3.47 | 23.0 |
| WC | 2.0 | True | 38.56 | 0.01 | 0.259 | 0.21-0.34 | 0.78-2.07 | 38.6 |
| WC | 3.0 | True | 55.74 | 0.012 | 0.179 | 0.14-0.23 | 0.54-1.44 | 55.9 |
| WC | 4.0 | True | 65.68 | 0.01 | 0.152 | 0.12-0.20 | 0.46-1.22 | 65.8 |
| WC | 4.9 | True | 70.54 | 0.001 | 0.142 | 0.11-0.18 | 0.43-1.13 | 70.4 |
| WC | 6.0 | False | 71.75 | -0.021 | 0.139 | 0.11-0.18 | 0.42-1.12 | 71.9 |
| JR | 100.0 | False | 10.5 | -0.002 | 0.952 | 0.76-1.24 | 2.86-7.62 | 10.5 |
| JR | 150.0 | False | 10.93 | -0.01 | 0.915 | 0.73-1.19 | 2.75-7.32 | 10.9 |
| JR | 220.0 | False | 11.18 | -0.012 | 0.894 | 0.72-1.16 | 2.68-7.16 | 11.2 |
| JR | 330.0 | True | 11.14 | 0.003 | 0.898 | 0.72-1.17 | 2.69-7.18 | 11.1 |
| JR | 400.0 | True | 10.91 | 0.025 | 0.916 | 0.73-1.19 | 2.75-7.33 | 10.9 |
| JR | 500.0 | True | 10.37 | 0.078 | 0.965 | 0.77-1.25 | 2.89-7.72 | 10.4 |
| JR | 700.0 | True | 8.28 | 0.331 | 1.207 | 0.97-1.57 | 3.62-9.66 | 8.3 |

## Spettro lineare vs simulato

| modello | drive | k | smorzamento | picco_lineare_hz | picco_simulato_hz | correlazione_logPSD_2_30Hz | errore_medio_log10 | std_osservata | tempo_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WC | 2.0 | 0.259 | 0.01 | 10.0 | 10.0 | 0.9981 | 0.029 | 0.000976224635309292 | 2.9 |
| WC | 1.4 | 0.563 | 0.079 | 10.0 | 10.0 | 0.9993 | 0.022 | 0.0009831389945102582 | 2.9 |
| WC | 1.3 | 1.293 | 0.379 | 9.5 | 9.75 | 0.9988 | 0.022 | 0.000996233248470839 | 2.9 |
| JR | 360.0 | 1.0 | 0.011 | 11.0 | 11.0 | 0.9987 | 0.026 | 0.028683096835618795 | 4.0 |
| JR | 500.0 | 1.0 | 0.078 | 10.5 | 10.5 | 0.999 | 0.022 | 0.029505346490870384 | 4.0 |
| JR | 680.0 | 1.0 | 0.29 | 8.75 | 8.75 | 0.9982 | 0.022 | 0.02971435783018661 | 4.0 |
