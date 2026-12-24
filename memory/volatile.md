# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-23

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## In corso
- Download LEMON giovani (143 soggetti, 92,3 GB) con `datalad get` dal clone in `data/raw/lemon/nm000179/`; lo lancia Pietro. Poi pulizia: solo `sub-*` giovani + README + dataset_description + CSV età (vedi `teorica.md`, 2026-12-23).
- Connettoma ENIGMA: piano approvato da Pietro (vedi `teorica.md`), da eseguire dopo il download LEMON.

## Deciso/discusso di recente
- Solo giovani 20–35, lista in `configs/lemon_subjects_young.txt`. sub-010002 (anziano) da scartare.
- Cartella `code/`, `.github/`, `.nemar/`, `participants.tsv/json` del clone: da eliminare (inutili).
- Ambienti conda: `wholebrain` creato e verificato (torch 2.13.0+cu130, CUDA True, sm_120); `export_tmp` (temporaneo, in `envs/`) da verificare.

## Fonti anatomiche (verificate sulla documentazione, vedi teorica.md 2026-12-23; NON ancora decise da Pietro)
- Proposta: DK 68; connettoma ENIGMA (log, sparso, no lunghezze, Python 3.10 → env a parte, export una tantum); leadfield MNE `fsaverage` + montaggio `fsaverage_1005`; gradiente Margulies via neuromaps (serve `wb_command`); null: `rotate_parcellation` / neuromaps.
- Aperto: connettoma con lunghezze (TVB, Rosen&Halgren) vs ENIGMA + distanze tra centroidi; pesi in log o lineari; peso/normalizzazione (forza media in ingresso, sensibilità riga/raggio spettrale).

## TODO a breve
- Controllo qualità su un soggetto giovane (canali, AFz, EC/EO, ampiezza).
- Pietro conferma le fonti → registrarle in `teorica.md` e nei config.
- Poi: struttura repo e dipendenze Python, nodo singolo WC/JR con test.
