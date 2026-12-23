# Memoria applicativa — mappa del codice

**Ultimo aggiornamento:** 2026-12-23

> Come sono distribuiti file/moduli, cosa fanno, come si connettono, convenzioni per il nuovo codice.
> Scopo: scrivere codice coerente **senza rileggere tutto il repo ogni volta**.
> Se un pezzo ha sostanza teorica (perché/risultati) → qui una riga di rimando a `teorica.md`.

## Struttura
Ancora **nessun codice**. Layout previsto (brief §13): `configs/`, `data/{raw,processed,external}`, `src/` (anatomy, nodes, simulate, linear_spectra, observation, features, lemon, fitting, nulls, diagnostics, plots), `scripts/01…06`, `tests/`, `results/`. Da adattare e poi aggiornare qui.

Stato reale della repo:
- `brief-claude-code-whole-brain-wc-jr.md` — brief completo del progetto (fonte delle decisioni).
- `memory/` — questa memoria (tracciata in git).
- `.gitignore` — esclude `data/raw|processed|external`, `main.pdf`, `results/runs|figures`, `.claude/`.
- `main.pdf` — slide del corso, locale, non versionato.
- `data/raw/lemon/nm000179/` — clone DataLad di LEMON (BIDS, raw BrainVision; non versionato). Per ogni soggetto: `sub-XXXXXX/eeg/*_task-resting_{eeg.vhdr,eeg.eeg,eeg.vmrk,channels.tsv,events.tsv}`.

## Moduli e responsabilità
| File/Modulo | Cosa fa | Si connette a |
|---|---|---|
| (nessuno ancora) |  |  |

## Convenzioni di codice
- Config esplicite (yaml), seed salvato in ogni run, nessun parametro magico (brief §13).
- Stessa funzione di feature per EEG reale e simulato; unità dichiarate (s/ms, Hz, µV o arbitrarie).
- Nomi che separano: anatomia / dinamica / osservazione.
- Lingua dei commenti e della memoria: italiano.
