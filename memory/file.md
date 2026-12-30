# Memoria applicativa — mappa del codice

**Ultimo aggiornamento:** 2026-12-29

> Come sono distribuiti file/moduli, cosa fanno, come si connettono, convenzioni per il nuovo codice.
> Scopo: scrivere codice coerente **senza rileggere tutto il repo ogni volta**.
> Se un pezzo ha sostanza teorica (perché/risultati) → qui una riga di rimando a `teorica.md`.

## Struttura
Codice avviato (anatomia). Layout previsto (brief §13): `configs/`, `data/{raw,processed,external}`, `src/` (anatomy, nodes, simulate, linear_spectra, observation, features, lemon, fitting, nulls, diagnostics, plots), `scripts/01…06`, `tests/`, `results/`. Da adattare e poi aggiornare qui.

Stato reale della repo:
- `brief-claude-code-whole-brain-wc-jr.md` — brief completo del progetto (fonte delle decisioni).
- `memory/` — questa memoria (tracciata in git).
- `data/external/enigma/` — `sc_ctx.npy`, `sc_ctx_labels.txt`, `gradient_fc1_dk68.csv` (export da `export_tmp`); `data/external/anatomy/` — `leadfield_dk68.npy`, `centroids_mm.npy`, `distances_mm.npy`, `region_names.txt`, `channel_names.txt` (tutto non versionato).
- `.gitignore` — esclude `data/raw|processed|external`, `main.pdf`, `results/fit/*/grezzi/`, `results/**/*.png`, `.claude/`.
- `main.pdf` — slide del corso, locale, non versionato.
- `data/raw/lemon/nm000179/` — clone DataLad di LEMON (BIDS, raw BrainVision; non versionato). Per ogni soggetto: `sub-XXXXXX/eeg/*_task-resting_{eeg.vhdr,eeg.eeg,eeg.vmrk,channels.tsv,events.tsv}`.

## Moduli e responsabilità
| File/Modulo | Cosa fa | Si connette a |
|---|---|---|
| `src/anatomy.py` | etichette DK (nomi ENIGMA↔MNE), canali LEMON, leadfield regionale 61×68, centroidi, distanze | MNE `fsaverage`; usato da `scripts/00_build_anatomy.py` |
| `scripts/00_build_anatomy.py` | salva leadfield/centroidi/distanze/nomi in `data/external/anatomy/` | `src/anatomy.py`, `data/external/enigma/sc_ctx_labels.txt`, `data/raw/lemon/nm000179` |
| `scripts/plot_connectome.py` | figura del connettoma (matrice, rete, peso vs distanza) in `results/anatomia/figure/` | `data/external/{enigma,anatomy}` |
| `envs/wholebrain.yml`, `envs/export_tmp.yml` | ambienti conda (principale con torch cu130; temporaneo per export ENIGMA/BrainSpace) | — |
| `configs/lemon_subjects_young.txt` | 143 soggetti giovani LEMON | download dati |
| `scripts/plot_anatomy_checks.py`, `plot_gradient_effect.py`, `plot_normalization.py` | figure di controllo (topografie leadfield, distanze/ritardi, gradiente, effetto su tau, normalizzazione) | `data/external/*` |
| `scripts/01_qc_subject.py` | QC di un soggetto LEMON: blocchi EC/EO, ampiezze, spettri, alfa; figure + tabelle in `results/qc_lemon/` | `data/raw/lemon/<sub>`, `events.tsv` (NON il .vmrk: codici rinumerati) |
| `src/nodes.py` | nodi singoli WC e JR: punti fisso, Jacobiana, modi (frequenza, smorzamento), PSD lineare, simulazione (Heun stocastico / RK4), `time_scale` | usato da `scripts/02_single_node.py`, `tests/test_nodes.py` |
| `scripts/02_single_node.py` | Milestone 1: biforcazioni, regimi, Hopf, mappa scala temporale, tracce, spettro lineare vs simulato; tabelle `results/nodo_singolo/{tabelle,grezzi,report}/` | `src/nodes.py` |
| `tests/test_anatomy.py`, `tests/test_nodes.py` | 16 test pytest (normalizzazione, punti fisso, time_scale, spettro lineare = simulato, integratore) | — |
| `src/synthetic.py` | anatomia SINTETICA (`synthetic_anatomy`) per testare senza dati; `Anatomy` (C, D, L, centroidi, h); `load_real_anatomy`/`get_anatomy` leggono `data/external/` se esiste | tutto il resto |
| `src/network.py` | rete di N nodi con ritardi: `Network` (modello, Cn, D, v, G, drive, time_scale scalare o (n,), sigma, delay_scale), punto fisso di rete (Newton + continuazione), Jacobiana a blocchi, `gradient_time_scale`; i nodi in `nodes.py` hanno ora `drift(y, inp)` e `coupling_output` | `nodes.py`; usato da linear_spectra/simulate/diagnostics/fitting |
| `src/linear_spectra.py` | cross-spettro analitico della rete linearizzata con ritardi: formula di Woodbury (n x n invece di n*ns), `hx_bruteforce` per i test | `network.py` |
| `src/simulate.py` | simulazione NON lineare con ritardi (Heun stocastico, buffer circolare), riferimento del ramo lineare | `network.py` |
| `src/observation.py` | modello di osservazione: leadfield, guadagno, fondo piatto, average reference; ciclo interno `fit_gain_floor` | `fitting.py` |
| `src/features.py` | PSD/cross-spettro/coerenza immaginaria/dwPLI, pesi in frequenza (stessa funzione per dati reali e simulati), versioni su epoche | `lemon.py`, `fitting.py` |
| `src/diagnostics.py` | stabilita' CON ritardi (Nyquist adattivo), regime, sweep (G, ritardi...), `compensated_g0`, etichetta origine alfa | `linear_spectra.py` |
| `src/fitting.py` | `FitSpec`, fit globale (DE + Nelder-Mead) su log-PSD, parameter/model recovery, split-half (tetto e fit) | tutto |
| `src/nulls.py` | null: connettoma rimescolato/geometrico, ritardi rimescolati/uniformi/nulli, gradiente permutato/spin/postero-anteriore | `fitting.FitSpec(connectome=..., delays_D=...)` |
| `src/lemon.py` | preprocessing LEMON: blocchi EC, epoche da 2 s, canali anomali, rigetto, `load_subject_ec` (MNE). Testato SOLO su file BrainVision sintetico | `features.py` |
| `scripts/03_synthetic_pipeline.py`, `04_nulls_synthetic.py` | pipeline sintetica end-to-end (Milestone 2) e protocollo dei null su dati sintetici (Milestone 5) | `src/*` |
| `configs/models.yaml`, `src/config.py` | parametri espliciti di nodi, limiti, fit, null (PROPOSTE marcate); `fitspec_from_config(model, anatomy, variant=...)` costruisce il `FitSpec` dai yaml (test: coincide con `fitting.default_bounds`) | `fitting.py` |
| `tests/test_network.py`, `test_diagnostics.py`, `test_fitting.py`, `test_features_lemon_nulls.py` | test della rete, Nyquist, fit/recovery, feature, lemon (I/O sintetico), null. Marcatore `slow` (`pytest.ini`) | — |
| `requirements.txt`, `.venv/` | ambiente Windows (senza conda): `python -m venv .venv` + `pip install -r requirements.txt` | — |

## Convenzioni di codice
- `results/`: una cartella per esperimento (`anatomia/`, `qc_lemon/`, `nodo_singolo/`, `sintetico/`, `principio/`, `fit/<run>/`), dentro ognuna sottocartelle per tipo: `figure/`, `tabelle/`, `report/` (md), `grezzi/`.
- Config esplicite (yaml), seed salvato in ogni run, nessun parametro magico (brief §13).
- Stessa funzione di feature per EEG reale e simulato; unità dichiarate (s/ms, Hz, µV o arbitrarie).
- Nomi che separano: anatomia / dinamica / osservazione.
- Lingua dei commenti e della memoria: italiano.

## Aggiunte 2026-12-27
- `src/warnlog.py` (attivato da `src/__init__.py`): warnings, logging ed errori non bloccanti in `results/log/avvisi.log`; a schermo solo barre ed errori bloccanti (copiati anche nel file).
- `src/progress.py` (`P`): barre a due righe (totale + fit in corso, errore migliore) e `progresso.json`; no-op finché non si chiama `P.open`. Usato da 02, 03, 04, 05, 06 (`analyse(label=, status_path=)`), 08, 09. Lanciare con `OMP_NUM_THREADS=1` se `--workers -1`.
- `features.windowed_spectrum` (finestra dei dati applicata al modello; `FitSpec.window_s`, None = spettro esatto); `pipeline.summarise_nulls` e repliche dei null; `fitting.split_half_fit` anche con connettività della metà non usata.
- `scripts/08_recovery.py` (`--variant wc_slow|wc_fast` come i fit) -> `results/recupero/`; `scripts/09_alpha_origin.py <run>` -> `results/fit/<run>/{tabelle,report,figure}/`.
- `scripts/10_formula_vs_simulation.py <run...>` (dopo 06): dati/formula/simulazione a 3 livelli di rumore, sincronia, zona stabile -> `results/fit/<run>/`; provato solo su risultati finti e simulazioni corte.
- `scripts/11_full_picture.py <run...>` (dopo 06, senza rifittare): spettro e sincronia per banda (delta/theta/alfa/beta/tutto) con tetto e split-half -> `results/fit/<run>/{tabelle,report,figure}/quadro_completo.*`. Richiesta di Pietro: giudicare il modello sul quadro completo, non solo sull'alfa.
- `scripts/run_fino_5.sh [notte] [N]`: recupero WC lento/veloce e fit LEMON (WC lento, WC veloce, JR) in fila; meta' processore se senza `notte`, riparte dal passo N.

## Aggiunte 2026-12-26 (parallelizzazione, connettivita', esplorazione, script, figure)
| File | Cosa fa | Si connette a |
|---|---|---|
| `src/connectivity.py` | connettivita' immaginaria (|coerenza immaginaria| in banda, default alfa) PREDETTA dal modello (analitica) e MISURATA nei dati; `topography_similarity` (Pearson/Spearman), `split_half_reproducibility` (tetto) | `features.py`, `observation.py`, `linear_spectra.py` |
| `src/exploration.py` | `describe_solution` (tau effettivo, picco, regime, drive effettivo, stato), `explore_from_minimum` (si allontana dal minimo passo passo e si ferma al cambio di stato = regime + banda del picco), `limits_table` | `fitting.py`, `diagnostics.py` |
| `src/pipeline.py` | `synthetic_recording` (EEG finto dalla simulazione non lineare), `group_from_features`, `null_specs`, `analyse` (fit + connettivita' + esplorazione + null), `save_run`/`load_run` | tutto |
| `src/plots.py` | 8 figure esplicative con didascalia "Come leggerla" | `pipeline.py`, `nodes.py` |
| `scripts/05_extract_lemon_features.py` | LEMON -> `data/processed/lemon_ec_features.npz` (log-PSD e connettivita' per soggetto) + report | `lemon.py` |
| `scripts/06_fit_baseline.py` | fit completo su LEMON o sintetico (`--source`), `--observe E|E-I|both`, `--workers`; scrive `results/fit/<nome>/grezzi/` | `pipeline.py` |
| `scripts/07_make_figures.py` | figure di principio + figure dei run | `plots.py`, `pipeline.py` |
| `tests/test_connectivity_exploration.py`, `tests/test_pipeline_plots.py` | test di E-I, null geometrico, connettivita', workers, esplorazione, scansione, pipeline, figure, estrazione gruppo | — |
Novita' nei file esistenti: `nodes.WilsonCowan.observe` ("E" o "E-I"); `nulls.geometric_connectome_matched` (stessa scala dei pesi); `fitting`: `FitSpec.bounds_preset` ("wide" default / "proposed"), `wide_bounds`, `spec_bounds`, `_Loss` serializzabile, `fit_group(workers, n_init_samples, scan_time_scale)`, `parallel_map`; config: `wide_bounds` in `models.yaml`. Su Windows i processi paralleli richiedono `if __name__ == "__main__"` negli script.

## Aggiunte 2026-12-29 (fit per regione, versioni)
| File | Cosa fa | Si connette a |
|---|---|---|
| `src/regional.py` | rete JR o WC in torch (GPU) con spinta, scala temporale, rumore per regione; punto fisso (continuazione pseudo-transiente), `fit` (Adam + controllo di stabilità), `explore` (partenze su tutto l'intervallo), `subject_split` | `network.py`, `diagnostics.py`, `fitting.py` |
| `scripts/12_fit_regional.py` | un fit per regione (`--model jr|wc`, `--penalty`, `--start`, `--synthetic`) | `regional.py`; parte dai run di `06` |
| `scripts/13_penalty_sweep.py` | serie di penalità per JR e WC -> `results/fit/penalita_<modello>/`; `--resume` continua | lancia `12` |
| `src/versions.py` | `keep()`: prima di scrivere salva i risultati precedenti in `results/versioni/<data_ora>_<script>/` | chiamata da tutti gli script |
| `tests/test_regional.py` | torch = numpy (JR e WC), gradiente, distorsione della sincronia | — |

## Aggiunte 2026-12-30
- `scripts/14_capacity.py`: fit solo spettro / spettro e mappa / solo mappa, dati finti e veri, JR e WC; riusa partenze e lancio di `13`. `--out` per prove brevi.
- `12_fit_regional.py`: `--w-spec 0` (solo sincronia), `--target <npz>` (bersaglio finto pronto). `regional.fit(w_spec=...)`.
