# Formula contro simulazione, run lemon_jr

- parametri: G 154.2, spinta 315.7, velocita' 0.9291; guadagno 0.1342, fondo 0.06061
- quota dello spettro F spiegata dal fondo di misura (mediana): 14%
- errore del fit F-D: 0.327; differenza tra due meta' dei soggetti (tetto): 0.01439
- simulazioni di 2000 s; livello 1 = fluttuazione regionale 0.15

| livello | F-S | S-D | F-S / F-D | rumore di stima | esito |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 0.0008112 | 0.3264 | 0.00248 | 0.00083 | formula valida |
| 1 | 0.0008086 | 0.3268 | 0.00247 | 0.00083 | formula valida |
| 3 | 0.0009804 | 0.3305 | 0.003 | 0.00082 | formula valida |

## Sincronia (correlazione tra coppie di elettrodi, mediana sulle frequenze, livello 1)
- formula contro dati 0.11; simulazione contro dati 0.10; formula contro simulazione 0.06

## Zona stabile
- 64% dei limiti e' stabile (512 punti di griglia)

## Distanza da un cambio di stato (esplorazione del fit)
| parametro | verso | cosa succede | ultimo valore uguale | primo valore diverso |
| --- | --- | --- | --- | --- |
| G | aumenta | cambio di stato | 154.1882309153947 | 177.3164655527039 |
| G | diminuisce | cambio di stato | 116.5884543783703 | 101.38126467684376 |
| drive | aumenta | cambio di stato | 363.05093353231644 | 417.50857356216386 |
| drive | diminuisce | cambio di stato | 315.69646394114477 | 274.51866429664767 |
| time_scale | aumenta | cambio di stato | 0.9290822687637947 | 1.068444609078364 |
| time_scale | diminuisce | cambio di stato | 0.8078976250119955 | 0.7025196739234744 |
