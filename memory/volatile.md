# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-29

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-29)
- `run_fino_5.sh` completato. Errore fit LEMON: JR 0,327, WC veloce 0,360, WC lento 0,438 (tetto 0,014); sincronia modello-dati r circa 0,08 (tetto 0,97). Provvisorio: formula non ancora controllata con la simulazione.
- Test veloci: 81 passati (2026-12-29).

## Esito `run_analisi.sh` (2026-12-29)
- Spettro: formula = simulazione nei tre punti (WC veloce non a rumore 3x). Errore dei modelli: soprattutto alfa (fattore 2,1-2,9) e gobba a 18-20 Hz.
- Sincronia: ampiezza mediana |imcoh| dati 0,054, JR 0,0009, WC 0,00001: i modelli non ne producono quasi; la correlazione tra mappe e formula-contro-simulazione su di essa dicono poco.
- Alfa/picco: JR di rete (indipendente dai ritardi), WC locale; tutti si spengono senza rumore.

## Fit per regione (2026-12-29, `src/regional.py`, `scripts/12_fit_regional.py`, torch/GPU, ~1 min)
- JR con spinta, scala temporale, rumore per regione; errore = spettro + sincronia; 12 canali fuori. LEMON: errore spettro x1,70 -> x1,33 (x1,34 sui canali fuori); parametri comuni con lo stesso errore: x1,69. Recupero sintetico: r 0,58 / 0,78 / 0,86.
- ATTENZIONE: |imcoh| dei dati ha una distorsione da epoche finite (~55-60% della forza); ora applicata anche al modello. Sui canali fuori la MAPPA della sincronia non supera il modello senza sincronia.
- Aperto: valori regionali molto sparsi (penalita' 0,05 non studiata), un solo avvio, non controllato con simulazione non lineare.

## Prossimo (in ordine)
1. Scegliere la penalita' (valori regionali sensati) e ripetere con avvii diversi.
2. Guardare se i valori regionali seguono gradiente o posizione.
3. Controllo con simulazione non lineare; poi connettoma rimescolato (null) con gli stessi parametri liberi.

## Decisioni di Pietro (2026-12-27)
tau_I/tau_E = 1 per ora (stime più avanti se il modello regge); JR accoppiato con S(y1-y2) in p; soglie QC z=3, 150 uV, min 30 epoche; coerenza immaginaria alfa; 20 surrogati.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/models.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
