# Memoria applicativa — mappa del codice

**Ultimo aggiornamento:** 2026-12-24

> Come sono distribuiti file/moduli, cosa fanno, come si connettono, convenzioni per il nuovo codice.
> Scopo: scrivere codice coerente **senza rileggere tutto il repo ogni volta**.
> Se un pezzo ha sostanza teorica (perché/risultati) → qui una riga di rimando a `teorica.md`.

## Struttura
Codice avviato (anatomia). Layout previsto (brief §13): `configs/`, `data/{raw,processed,external}`, `src/` (anatomy, nodes, simulate, linear_spectra, observation, features, lemon, fitting, nulls, diagnostics, plots), `scripts/01…06`, `tests/`, `results/`. Da adattare e poi aggiornare qui.

Stato reale della repo:
- `brief-claude-code-whole-brain-wc-jr.md` — brief completo del progetto (fonte delle decisioni).
- `memory/` — questa memoria (tracciata in git).
- `data/external/enigma/` — `sc_ctx.npy`, `sc_ctx_labels.txt`, `gradient_fc1_dk68.csv` (export da `export_tmp`); `data/external/anatomy/` — `leadfield_dk68.npy`, `centroids_mm.npy`, `distances_mm.npy`, `region_names.txt`, `channel_names.txt` (tutto non versionato).
- `.gitignore` — esclude `data/raw|processed|external`, `main.pdf`, `results/runs|figures`, `.claude/`.
- `main.pdf` — slide del corso, locale, non versionato.
- `data/raw/lemon/nm000179/` — clone DataLad di LEMON (BIDS, raw BrainVision; non versionato). Per ogni soggetto: `sub-XXXXXX/eeg/*_task-resting_{eeg.vhdr,eeg.eeg,eeg.vmrk,channels.tsv,events.tsv}`.

## Moduli e responsabilità
| File/Modulo | Cosa fa | Si connette a |
|---|---|---|
| `src/anatomy.py` | etichette DK (nomi ENIGMA↔MNE), canali LEMON, leadfield regionale 61×68, centroidi, distanze | MNE `fsaverage`; usato da `scripts/00_build_anatomy.py` |
| `scripts/00_build_anatomy.py` | salva leadfield/centroidi/distanze/nomi in `data/external/anatomy/` | `src/anatomy.py`, `data/external/enigma/sc_ctx_labels.txt`, `data/raw/lemon/nm000179` |
| `scripts/plot_connectome.py` | figura del connettoma (matrice, rete, peso vs distanza) in `results/figures/` | `data/external/{enigma,anatomy}` |
| `envs/wholebrain.yml`, `envs/export_tmp.yml` | ambienti conda (principale con torch cu130; temporaneo per export ENIGMA/BrainSpace) | — |
| `configs/lemon_subjects_young.txt` | 143 soggetti giovani LEMON | download dati |
| `scripts/plot_anatomy_checks.py`, `plot_gradient_effect.py`, `plot_normalization.py` | figure di controllo (topografie leadfield, distanze/ritardi, gradiente, effetto su tau, normalizzazione) | `data/external/*` |
| `scripts/01_qc_subject.py` | QC di un soggetto LEMON: blocchi EC/EO, ampiezze, spettri, alfa; figure + tabelle in `results/{figures,tables}` | `data/raw/lemon/<sub>`, `events.tsv` (NON il .vmrk: codici rinumerati) |
| `src/nodes.py` | nodi singoli WC e JR: punti fisso, Jacobiana, modi (frequenza, smorzamento), PSD lineare, simulazione (Heun stocastico / RK4), `time_scale` | usato da `scripts/02_single_node.py`, `tests/test_nodes.py` |
| `scripts/02_single_node.py` | Milestone 1: biforcazioni, regimi, Hopf, mappa scala temporale, tracce, spettro lineare vs simulato; tabelle `results/tables/nodo_*.csv` e `nodo_singolo.md` | `src/nodes.py` |
| `tests/test_anatomy.py`, `tests/test_nodes.py` | 16 test pytest (normalizzazione, punti fisso, time_scale, spettro lineare = simulato, integratore) | — |

## Convenzioni di codice
- Config esplicite (yaml), seed salvato in ogni run, nessun parametro magico (brief §13).
- Stessa funzione di feature per EEG reale e simulato; unità dichiarate (s/ms, Hz, µV o arbitrarie).
- Nomi che separano: anatomia / dinamica / osservazione.
- Lingua dei commenti e della memoria: italiano.
