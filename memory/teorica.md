# Memoria teorica

**Ultimo aggiornamento:** 2026-12-23

> Sapere stabile: fondamenta + storico dei ragionamenti, risultati e loro significato,
> il *perché* delle direzioni prese. Cresce nel tempo, senza doppioni.
> Il brief completo è in `brief-claude-code-whole-brain-wc-jr.md` (radice repo): qui solo l'essenziale e le decisioni prese.

## Fondamenta (immutabile)
- **Genesi del progetto:** progetto d'esame magistrale di Computational Neuroscience (prof. D'Onofrio), studente Pietro Mihelj. A lezione visti modelli a 1–2 popolazioni (Wilson–Cowan). Il prof ha approvato in linea di principio un progetto multi-popolazione, chiedendo controllo letteratura. Separato dal progetto hvEEGNet (prof.ssa Cisotto): non mescolare.
- **Obiettivi:** domanda scientifica = quali proprietà dell'EEG a riposo richiedono la specifica rete anatomica, e la risposta cambia tra Wilson–Cowan (WC) e Jansen–Rit (JR)? Modello whole-brain ~68 regioni, connettoma template, ritardi da distanza, leadfield approssimato; stessa pipeline per i due nodi. Non è un digital twin individuale. Risultato negativo accettabile se controlli puliti. Non spacciare WC/JR whole-brain per novità: il contributo è il benchmark controllato.
- **KPI / criteri di accettazione:** pipeline sintetica riproduce feature note; lineare e simulato concordano in regime stabile; parameter/model recovery dichiarano cosa è identificabile; fit LEMON split-half stabile; connettività held-out riproducibile nei dati prima di usarla; null rifittati; regime/smorzamento riportati per ogni fit; nessun claim oltre i controlli (anatomia, nodo, gradiente).
- **Stato di partenza (2026-12-23):** solo il brief e la repo; nessun codice. Dati: solo LEMON (nessun altro EEG).

## Decisioni di impianto (dal brief, §2–§11)
- Fit su log-spettro per canale ~2–30 Hz; ~5 parametri liberi: G, drive, scala temporale, guadagno globale, fondo piatto. Connettività (coerenza immaginaria o dwPLI) = validazione non fittata.
- Tre categorie da non confondere in nomi/config/figure: vincoli anatomici (atlante, connettoma, ritardi, leadfield), vincoli dinamici (G, drive, scala temporale, regime), modello di osservazione (leadfield + variabile EEG + guadagno + fondo + riferimento).
- Fit principale in regime lineare (punto fisso); simulazioni non lineari solo su casi selezionati.
- Tagli decisi: niente TUAB, multi-risoluzione, classi di regioni, plasticità hebbiana, specparam come target, fit individuale come predizione.
- Modifica principale solo dopo baseline: gradiente corticale τᵢ = τ₀·e^(γhᵢ) (un solo parametro γ).

## Storico ragionamenti e risultati
### 2026-12-23 — Dati: solo LEMON, ispezione del dataset NEMAR nm000179
- Decisione di Pietro: gli EEG generici che aveva sul PC sono stati eliminati; si usa solo LEMON (sintetici per i test del codice).
- Il dataset NEMAR ha solo il **raw** BrainVision (.vhdr/.eeg/.vmrk), non il preprocessato: serve preprocessing nostro (MNE). Scelta ritenuta giusta: il brief vuole controllo su filtro, canali cattivi e riferimento coerente col modello.
- 215 soggetti, ~633 MB ciascuno, ~136 GB totali; ogni file contiene alternati EO ed EC (~60 s), quindi non si può scaricare solo EC. 5 soggetti assenti (sub-010235, -237, -259, -281, -293).
- 2500 Hz, 1022 s, riferimento online FCz (FCz non è tra i canali), 61 EEG (incluso AFz, che la README dà come massa: da verificare) + VEOG = 62. Marker: S210 = occhi chiusi, S200 = occhi aperti.
- `participants.tsv` NEMAR ha età/sesso **tutti n/a**: gruppo giovane/anziano non identificabile da lì. Fonte alternativa: `META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv` sul server originale MPI (ftp.gwdg.de, 39 KB). Da scaricare e incrociare con gli ID.
- Contenuto del dataset (README NEMAR): giovani 20–35 anni N=153, anziani 59–77 N=74 (conteggi della README originale; il dataset ha 215 soggetti).
- `.github/` e `.nemar/` dentro il clone sono infrastruttura NEMAR (workflow di validazione/DOI, metadati): irrilevanti per il progetto. `.nemar/availability-report.json` conferma 430 file (215 × .eeg + .vhdr) e 136,28 GB, dataset completo.
