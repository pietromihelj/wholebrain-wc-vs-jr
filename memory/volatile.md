# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-28

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-28)
- Codice completo fino al fit, con barre e log. Test veloci non rilanciati dopo il log e `--variant`; `04` non riprovato dopo le barre.
- Recupero con limiti larghi fatto per WC e JR (esito in teorica.md).
- Dataset LEMON pronto: `data/processed/lemon_ec_features.npz` (solo su questo PC, gitignorato). Nessun fit su dati veri.

## Prossimo (in ordine)
1. `bash scripts/run_fino_5.sh`: recupero `wc_slow`/`wc_fast` e tre fit LEMON; poi guardare i risultati.
2. `07` (figure) e `09` (origine dell'alfa).
3. Null completi (20 surrogati) di notte: stima non misurata 15-20 h o piu' per modello. Poi EEG di WC da `E-I`.

## Decisioni di Pietro (2026-12-27)
tau_I/tau_E = 1 per ora (stime più avanti se il modello regge); JR accoppiato con S(y1-y2) in p; soglie QC z=3, 150 uV, min 30 epoche; coerenza immaginaria alfa; 20 surrogati.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/models.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
