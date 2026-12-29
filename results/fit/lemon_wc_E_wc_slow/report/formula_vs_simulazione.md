# Formula contro simulazione, run lemon_wc_E_wc_slow

- parametri: G 8.645, spinta 6.888, velocita' 0.43; guadagno 0.2207, fondo 0.08314
- quota dello spettro F spiegata dal fondo di misura (mediana): 20%
- errore del fit F-D: 0.438; differenza tra due meta' dei soggetti (tetto): 0.01439
- simulazioni di 2000 s; livello 1 = fluttuazione regionale 0.004

| livello | F-S | S-D | F-S / F-D | rumore di stima | esito |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 0.000924 | 0.4363 | 0.00211 | 0.00076 | formula valida |
| 1 | 0.0009241 | 0.4363 | 0.00211 | 0.00076 | formula valida |
| 3 | 0.0009245 | 0.4363 | 0.00211 | 0.00076 | formula valida |

## Sincronia (correlazione tra coppie di elettrodi, mediana sulle frequenze, livello 1)
- formula contro dati 0.09; simulazione contro dati 0.07; formula contro simulazione 0.01

## Zona stabile
- 53% dei limiti e' stabile (512 punti di griglia)

## Distanza da un cambio di stato (esplorazione del fit)
| parametro | verso | cosa succede | ultimo valore uguale | primo valore diverso |
| --- | --- | --- | --- | --- |
| G | aumenta | limite del parametro | 19.995652872405124 | 20.0 |
| G | diminuisce | nessun cambio entro i passi | nan | nan |
| drive | aumenta | limite del parametro | 10.476114789095961 | 12.0 |
| drive | diminuisce | cambio di stato | 6.888215526651411 | 5.989752631870793 |
| time_scale | aumenta | limite del parametro | 0.43 | 0.43 |
| time_scale | diminuisce | limite del parametro | 0.14056776275385205 | 0.14 |
