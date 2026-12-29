# Protocollo di memoria — `memory/`

> Questo file è il **manuale** della memoria, NON memoria di contenuto.
> Leggilo quando devi capire **come** è organizzata la memoria o **come** aggiornarla.
> Non va riletto a ogni sessione: per lavorare bastano `volatile.md` + il file di dominio.

## 0. TL;DR
Memoria divisa **per tipo di contenuto** (non per tempo):
- **`volatile.md`** — cosa facciamo ORA (sempre caricato, corto).
- **`file.md`** — memoria *applicativa*: quali file esistono, cosa fanno, come si collegano.
- **`teorica.md`** — memoria *teorica* (il cuore): fondamenta immutabili + storico dei ragionamenti, risultati, "perché", significato degli esperimenti.
- **`risultati.md`** — numeri dei fit con commento (leggilo quando si interpretano risultati).
- **`README.md`** (questo) — il manuale.

Regola madre: **un fatto vive in UN solo file**; `volatile` resta corto; ciò che è concluso si **promuove** a `teorica`/`file` e si **rimuove** da `volatile`.

## 1. I file di memoria

| File | Cos'è | Caricalo quando... | Cadenza di update |
|---|---|---|---|
| `volatile.md` | Sessione corrente: cosa stiamo facendo ORA, deciso/discusso di recente, TODO a breve, contesto immediato. | **Sempre**, a inizio sessione. | Ogni sessione. |
| `file.md` | Memoria **applicativa**: quali file/moduli esistono, cosa fanno, come si connettono, convenzioni per strutturare nuovo codice in modo leggibile. | Stai per scrivere/rifattorizzare/creare codice. | Quando i file cambiano. |
| `teorica.md` | Memoria **teorica** (la più corposa): fondamenta + storico dei ragionamenti, risultati e loro significato, perché abbiamo preso una direzione, come si legge un esperimento. | Stai per ragionare, interpretare un risultato, progettare un esperimento. | A ogni nuovo risultato / insight / decisione. |
| `README.md` | Questo manuale. | Devi aggiornare la struttura della memoria. | Quasi mai. |

`teorica.md` **apre** con un blocco `## Fondamenta (immutabile)` — genesi del progetto, obiettivi, KPI, stato di partenza. Si tocca **solo** a cambi profondi di direzione. Tutto il resto del file cresce nel tempo (è anche la roadmap del "come e perché siamo arrivati qui").

## 2. Routing — dove va una nuova informazione
Per ogni fatto nuovo, chiediti in **quest'ordine** e fermati al primo "sì":
1. **È transitorio?** (cosa faccio ORA, deciso/discusso di recente, TODO a breve) → `volatile.md`.
2. **È sapere stabile?** (un risultato, una legge, un "perché", un'interpretazione, una decisione di direzione) → `teorica.md`.
3. **È strutturale/applicativo?** (esiste un file/modulo, cosa fa, come si collega, una convenzione di codice) → `file.md`.

Taglio dei casi misti: se un fatto è **sia teorico che applicativo**, la sostanza va in `teorica.md` e in `file.md` resta **una riga di rimando** (es. "denoise.py implementa il fine-tuning a coppie → vedi teorica.md §denoising"). **Mai duplicare il contenuto.**

## 3. Ciclo di aggiornamento

### A inizio sessione (bootstrap)
1. Leggi **sempre** `volatile.md`.
2. Leggi **solo** il file di dominio pertinente al compito (`teorica.md` per ragionare/interpretare; `file.md` per programmare). Non caricare tutto: è lo scopo della divisione.
3. Se non ricordi come è organizzata la memoria, leggi questo `README.md`.

### A fine sessione / dopo ogni passo importante
1. Aggiorna `volatile.md`: cosa è stato fatto, prossimi passi.
2. Se è emerso **sapere stabile** o un **file è cambiato** → aggiorna `teorica.md` / `file.md` secondo §2.
3. Aggiorna la riga `**Ultimo aggiornamento:** AAAA-MM-GG` nei file toccati.

### Promozione volatile → stabile (milestone)
Quando una voce di `volatile.md` è **conclusa** (esperimento finito, file creato, decisione presa, teorema verificato):
- spostane la **sostanza** nel file stabile giusto (`teorica.md` o `file.md`),
- **rimuovila** da `volatile.md`.
`volatile.md` deve restare **corto** (è caricato sempre → costa token a ogni sessione). Target: poche decine di righe.

### Potatura (anti-marcescenza)
- `volatile.md`: tieni solo l'orizzonte corrente; promuovi/scarta il resto.
- `teorica.md`: cresce, ma **niente doppioni**. Se un ragionamento è superato, **sostituiscilo** o marcalo `[superato AAAA-MM-GG: motivo]` — non accumulare versioni contraddittorie e comprimi i ragionamenti superati al massimo tralasciando vari dettagli.
- Periodicamente (o su richiesta) **consolida**.

## 4. Convenzioni di scrittura
- **Lingua:** italiano (come il resto del progetto).
- In cima a ogni file di contenuto: `**Ultimo aggiornamento:** AAAA-MM-GG`.
- Header brevi, bullet e tabelle; niente prosa lunga.
- **Un fatto = un posto.** Tra file usa rimandi di una riga, non copie.
- Marca l'immutabile (`## Fondamenta (immutabile)`) e il superato (`[superato …]`).
- **Token discipline:** questo manuale e lo storico dettagliato NON si rileggono a ogni giro; ciò che si carica sempre (`volatile.md`) resta minimale.

## 5. Regole d'oro
- ✅ Aggiorna `volatile.md` ogni sessione; ✅ promuovi e **pota**; ✅ un fatto → un solo file.
- ❌ Non duplicare contenuto tra file; ❌ non gonfiare `volatile.md` con teoria/storia; ❌ non toccare `## Fondamenta` se non per un reale cambio di direzione; ❌ non lasciare ragionamenti superati accanto ai nuovi.

---
### Nota di posizione
La memoria di progetto vive in **`memory/`** (radice del repo). È tenuta **fuori da `.claude/`**: su Windows la dir speciale `.claude/` fa scattare prompt di permesso a ogni edit della memoria nonostante le regole `allow`; fuori da `.claude/` il problema sparisce (aggiungi regole `Read/Edit/Write(memory/**)` in `.claude/settings.local.json` se vuoi edit senza prompt).
