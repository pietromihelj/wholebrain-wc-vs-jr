# Formula contro simulazione, run lemon_wc_E_wc_fast

- parametri: G 0.03078, spinta 1.287, velocita' 1.719; guadagno 0.0878, fondo 0.1016
- quota dello spettro F spiegata dal fondo di misura (mediana): 25%
- errore del fit F-D: 0.3598; differenza tra due meta' dei soggetti (tetto): 0.01439
- simulazioni di 2000 s; livello 1 = fluttuazione regionale 0.004

| livello | F-S | S-D | F-S / F-D | rumore di stima | esito |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 0.0009633 | 0.3571 | 0.00268 | 0.00079 | formula valida |
| 1 | 0.03223 | 0.3718 | 0.0896 | 0.00095 | formula valida |
| 3 | 0.4526 | 0.6699 | 1.26 | 0.00077 | formula NON valida qui |

## Sincronia (correlazione tra coppie di elettrodi, mediana sulle frequenze, livello 1)
- formula contro dati 0.02; simulazione contro dati 0.06; formula contro simulazione 0.06

## Zona stabile
- 53% dei limiti e' stabile (512 punti di griglia)

## Distanza da un cambio di stato (esplorazione del fit)
| parametro | verso | cosa succede | ultimo valore uguale | primo valore diverso |
| --- | --- | --- | --- | --- |
| G | aumenta | cambio di stato | 0.07118451647220995 | 0.08186219394304144 |
| G | diminuisce | nessun cambio entro i passi | nan | nan |
| drive | aumenta | cambio di stato | 1.2871704397727297 | 1.480246005738639 |
| drive | diminuisce | cambio di stato | 1.2871704397727297 | 1.1192786432806348 |
| time_scale | aumenta | limite del parametro | 1.9772992194838876 | 2.0 |
| time_scale | diminuisce | cambio di stato | 1.1305272462484843 | 0.983067170650856 |
