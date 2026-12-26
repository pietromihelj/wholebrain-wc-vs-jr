# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-24 (ultimo stato: codice sintetico completo, push fatto)

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## In corso
- Download LEMON giovani (143 soggetti, 92,3 GB) con `datalad get` dal clone in `data/raw/lemon/nm000179/`; lo lancia Pietro. Poi pulizia: solo `sub-*` giovani + README + dataset_description + CSV età (vedi `teorica.md`, 2026-12-23).
- Connettoma ENIGMA: piano approvato da Pietro (vedi `teorica.md`), da eseguire dopo il download LEMON.

## Deciso/discusso di recente
- Solo giovani 20–35, lista in `configs/lemon_subjects_young.txt`. sub-010002 (anziano) da scartare.
- Cartella `code/`, `.github/`, `.nemar/`, `participants.tsv/json` del clone: da eliminare (inutili).
- Ambienti conda: `wholebrain` creato e verificato (torch 2.13.0+cu130, CUDA True, sm_120); `export_tmp` (temporaneo, in `envs/`) da verificare.

## Anatomia (fatta, vedi teorica.md 2026-12-24)
- DK 68 + connettoma ENIGMA (valori così come sono) + leadfield 61×68 + distanze + gradiente DK68: costruiti in `data/external/`. Deciso: v = 5 m/s (sensibilità 3–10). Aperto: normalizzazione del connettoma (forza media in ingresso).

## TODO a breve
- Controllo qualità su un soggetto giovane (canali, AFz, EC/EO, ampiezza).
- Scrivere il config base (`configs/base.yaml`) con atlante, v, normalizzazione.
- Poi: struttura repo e dipendenze Python, nodo singolo WC/JR con test.

## Figure di controllo (2026-12-24)
- `scripts/plot_anatomy_checks.py` -> `results/figures/{leadfield_topografie,distanze_ritardi,gradiente_h}.png` (gitignorate, si rigenerano). `scripts/plot_connectome.py` -> `connectome_enigma.png`.
- Regola di Pietro: ogni controllo ha una figura; ogni termine tecnico (Conte69, fsLR, DK, leadfield, v) va spiegato in parole semplici quando lo uso come motivazione.
- Pannello B del connettoma: frontalpole L/R sembrano isolati perche' i loro archi (10 e 16) sono tutti sotto la soglia top-25% (9,15; peso max 9,02/8,85). Non sono isolati nel connettoma. Stessa cosa per entorhinal L/R.
- Gradiente: h standardizzato (z) prima di usare gamma (h grezzo va da -5,9 a +8,4, sd 4,1). Con gamma=0.2 il rapporto tau max/min tra regioni e' 2,0. corr(h, y anteriore-posteriore)=0,58: il gradiente e la mappa postero-anteriore (null concorrente del brief) sono parzialmente confusi, quindi il null e' necessario. Figura: `scripts/plot_gradient_effect.py`.

## Stato 2026-12-24 (sera)
- Seed = 69 (scelto da Pietro, in `configs/base.yaml`). v = 5 m/s confermato.
- Download LEMON finito e verificato (sola lettura): 143 giovani con `.eeg` reale + sub-010002 (anziano, da scartare); nessun giovane mancante; nessun processo datalad attivo. Pulizia da lanciare a Pietro (comandi dati): sposta sub-* giovani + README in `data/raw/lemon/`, cancella clone `nm000179` (libera ~87 GB della copia in .git/annex) e `participants.tsv`.
- Dopo la pulizia: rilanciare `python scripts/00_build_anatomy.py` (default ora `data/raw/lemon`) come controllo che i 143 channels.tsv siano identici.
- Normalizzazione connettoma: spiegata a Pietro (forza media vs raggio spettrale vs riga); forza media 151,8, raggio spettrale 173,5 (rapporto 1,14), forza min/max 34/330. Decisione ancora aperta. Figura: `scripts/plot_normalization.py`.
- Normalizzazione DECISA (Pietro, 2026-12-24): si usano A (forza media) e B (raggio spettrale); riga-per-riga scartata. Implementata `anatomy.normalize_connectome` + `tests/test_anatomy.py` (6 test ok). A e B differiscono di una costante (1,143): con G libero il fit e' identico, si fitta con A e si riporta G anche in B (G_B = 1,143*G_A). Vale solo se i bound/prior di G sono espressi nella scala usata.
- Pulizia LEMON FATTA: `data/raw/lemon/` ha 143 sub-* + README + dataset_description + CSV eta', 86 GB. `00_build_anatomy.py` rilanciato su di essa: 143 channels.tsv identici, leadfield/centroidi/distanze identici a prima.

## Stato 2026-12-24 (notte)
- Fatto: QC sub-010003 (`scripts/01_qc_subject.py`), nodi singoli WC/JR (`src/nodes.py`, `scripts/02_single_node.py`), 16 test ok. NON ancora committato.
- Prossimo: QC su un campione piu' ampio di soggetti (non solo sub-010003) per scegliere regole di esclusione canali/epoche; Milestone 2 (rete 68 regioni + ritardi + leadfield, EEG sintetico); decidere con Pietro la variabile EEG per WC (E vs E-I) e rapporto tau_I/tau_E (ora 1).
- Aperto: verificare verbatim massa/riferimento LEMON (testo Babayan 2019, parte non letta) e provenienza parametri WC72.

## Stato 2026-12-24 (altro PC, senza dati ne' conda)
- Su questo PC: Windows, `.venv` (Python 3.11) + `requirements.txt`; NIENTE dati (LEMON/ENIGMA/fsaverage) ne' conda. Lavoro fatto SOLO su dati sintetici.
- Scritti e testati (vedi `file.md`): rete con ritardi, spettri lineari (Woodbury), simulazione non lineare, osservazione, feature, Nyquist con ritardi, fit + recovery + split-half, null, lemon (I/O testato su BrainVision finto), config yaml, script 03/04. 69 test, TUTTI passano (corsa completa ~25 min; l'e2e rumoroso e' stato corretto: vedi teorica.md). `pytest -m "not slow"` e' la corsa veloce.
- Committato (f6bc88c) e pushato su GitHub. Nessun fit su dati veri.
- Decisioni APERTE per Pietro: (1) variabile EEG WC (E vs E-I) e tau_I/tau_E; (2) come accoppiare JR (S(y1-y2) in p, scelta mia) e confrontare G; (3) pesi in frequenza (proposta log_freq); (4) limiti dei parametri (proposte in `configs/models.yaml`); (5) soglie QC LEMON (canali: z>3, epoche p2p>150 uV; interpolare i canali anomali); (6) scala dei pesi del null geometrico; (7) soglia smorzamento per "risonanza rumorosa" (0,1).
- Da fare quando ci sono i dati: `00_build_anatomy.py` + export ENIGMA per `data/external/`, QC su piu' soggetti, `load_subject_ec` su LEMON, centroidi sulla sfera per lo spin test, controllo che il formato di `gradient_fc1_dk68.csv` sia letto bene da `load_real_anatomy`.

- REGOLA: run sintetici = solo verifica del codice, nessuna conclusione (tranne nodo singolo). I run `sint_wc68`/`sint_jr68` in results/runs non vanno interpretati.
