# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-31

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## Dove siamo (2026-12-31)
Ramo `ottimizzazione`, committato e pushato; **non** unito a `main`. Unico metodo: imbuto Levenberg-Marquardt semplice.
Storia e decisioni: `teorica.md` §2026-12-30/31; numeri: `risultati.md`.
Pietro ha lanciato `prove/colab_prova.py` su Colab (codice finale mai eseguito prima).

## Prossimi passi
1. Ricevere l'uscita di Colab, correggere cio' che cade; scegliere solutore (nostro o cuSOLVER) e `in_parallelo`.
2. **Se Colab va a buon fine: merge di `ottimizzazione` su `main`** (deciso da Pietro).
3. A casa (Linux Fedora, CUDA, RTX 5080): tempo per passo; prima `--fasi anatomia controlli`, poi il resto.
4. Primo fit completo a 68 regioni. Limiti in `configs/limiti.yaml` ancora PROVVISORI.

## Regole operative
I fit lunghi li lancia Pietro. Cambiato codice o scelte: alzare `versione`. Verifica sui SOGGETTI. WC e JR: pipeline identica. Il test si apre una volta.

## Aperto
- `sub-010203` senza `events.tsv` (saltato): capire se si recupera dal `.vmrk`.
- Scelte ancora con la proposta di default: pesi in frequenza, limiti dei parametri (`configs/limiti.yaml`), scala dei pesi del null geometrico, soglia smorzamento 0,1.
- Verificare il riferimento/massa LEMON (Babayan 2019) e la provenienza dei parametri WC.

## Regole di Pietro
Ogni controllo ha la sua figura; ogni termine tecnico va spiegato in parole semplici; i run sintetici verificano solo il codice (tranne il nodo singolo).
