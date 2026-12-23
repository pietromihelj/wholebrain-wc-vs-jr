# Volatile — sessione corrente

**Ultimo aggiornamento:** 2026-12-23

> Cosa stiamo facendo ORA. Sempre caricato → tienilo corto (poche decine di righe).
> Ciò che è concluso si promuove a `teorica.md`/`file.md` e si rimuove da qui.

## In corso
- Setup iniziale: repo GitHub fatta (privata, `pietromihelj/wholebrain-wc-vs-jr`), memoria in `memory/`.
- Download LEMON: clone DataLad dei soli metadati fatto in `data/raw/lemon/nm000179/`; contenuti .eeg NON ancora scaricati (decide/lancia Pietro).
- Pietro sta verificando di persona le fonti anatomiche proposte.

## Deciso/discusso di recente
- Repo privata; `main.pdf` (slide del prof) e dati pesanti in `.gitignore`.
- Solo LEMON, niente altri dataset. Dati raw (2500 Hz): preprocessing nostro.
- Download: tutti i 215 soggetti (~136 GB) con `datalad get` (S3 pubblico).
- NON scritto nelle regole di permesso (`.claude/settings.local.json`): la skill lo prevede ma su Linux non serve.

## Fonti anatomiche proposte (NON ancora decise)
- Atlante: Desikan–Killiany 68. Connettoma: ENIGMA Toolbox `load_sc()` (HCP, 207 sani, streamline count; nessuna lunghezza di fibra → distanze tra centroidi). Leadfield: MNE `fsaverage`, dipoli normali, media per parcella. Gradiente h: Margulies 2016 (neuromaps, fsLR → fsaverage → DK), null con spin test.
- Peso/normalizzazione: conteggio streamline medio di gruppo, simmetrico, diagonale 0, no soglia, divisione per la forza media in ingresso; sensibilità riga/raggio spettrale.

## TODO a breve
- Scaricare `META_File_IDs_...LEMON.csv` e ricavare gli ID giovani.
- Test su 1 soggetto: frequenza, canali (AFz?), riferimento, eventi EC/EO.
- Pietro conferma le fonti → registrarle in `teorica.md` e nei config.
- Poi: struttura repo e dipendenze Python, nodo singolo WC/JR con test.
