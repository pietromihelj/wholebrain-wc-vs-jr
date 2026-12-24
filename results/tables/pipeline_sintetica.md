# Pipeline sintetica (n=10 regioni, 8 canali, T=100 s, seed=69)

Dati SINTETICI: verifica del codice, nessuna conclusione scientifica.

## WC

- correlazione log-PSD lineare vs simulazione non lineare ai parametri veri: 0.998
- regime (rete vera): risonanza rumorosa (vicino a Hopf); smorzamento a ritardo nullo 0.006
- fit: loss 2.34e-02, 4675 valutazioni, tempo 441 s, quota di potenza del fondo 0.02
- regime (rete fittata): risonanza rumorosa (vicino a Hopf)
- picco della PSD media: G=0 compensato 10.0 Hz, rete 10.0 Hz, senza ritardi 10.0 Hz -> locale (nodo): il picco c'e' gia' a G=0 e non dipende dai ritardi

| parametro | vero | stimato |
| --- | --- | --- |
| G | 0.15 | 0.2374 |
| drive | 1.8 | 1.73 |
| time_scale | 0.3 | 0.3152 |
| gain | 1 | 0.001997 |

## JR

- correlazione log-PSD lineare vs simulazione non lineare ai parametri veri: 0.997
- regime (rete vera): risonanza rumorosa (vicino a Hopf); smorzamento a ritardo nullo 0.017
- fit: loss 2.41e-02, 1678 valutazioni, tempo 238 s, quota di potenza del fondo 0.06
- regime (rete fittata): risonanza rumorosa (vicino a Hopf)
- picco della PSD media: G=0 compensato 10.0 Hz, rete 10.0 Hz, senza ritardi 10.0 Hz -> locale (nodo): il picco c'e' gia' a G=0 e non dipende dai ritardi

| parametro | vero | stimato |
| --- | --- | --- |
| G | 10 | 6.38 |
| drive | 400 | 404.2 |
| time_scale | 0.9 | 0.8963 |
| gain | 1 | 0.4998 |

