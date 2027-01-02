# Ambiente condiviso tra progetti

**Ultimo aggiornamento:** 2027-01-02

## Richiesta di Pietro (2027-01-02)
Un solo ambiente CUDA per tre progetti e dataset non duplicati: lo spazio sul disco non basta per tenerne uno per progetto.
Progetti: questo (WC vs JR), **Dense-hvEEGNet**, **un progetto su LLM**.

## Per il Claude Code che fa l'ambiente
1. Leggere i tre progetti (requisiti, import, versioni fissate, dati). Questa scheda descrive **solo il primo**.
2. Confrontare i vincoli: Python, torch/CUDA, pacchetti che si escludono (negli LLM in genere `transformers`, `flash-attn`, `bitsandbytes`, `xformers`: da verificare nel progetto).
3. Proporre a Pietro l'ambiente comune e la cartella dati comune **prima** di creare, cancellare o spostare qualcosa.
4. Se un conflitto è reale, dirlo: meglio due ambienti che uno rotto. Con lo stesso torch, conda/uv possono condividere i file dalla cache (verificare che lo facciano davvero).
5. Misurare lo spazio (`du -sh` su ambienti, cache conda/pip, dati) prima e dopo.

## Macchina
Fedora 44, kernel 7.2, driver NVIDIA 615.71 (CUDA 13.4), RTX 5080 (16 GB), conda 25.11 (solo canale conda-forge), Python di sistema 3.14.
Rilevato il 2026-12-23: ricontrollare.

Esiste `ml_env` (di un altro progetto): Python 3.11, torch 2.13.0+cu130, verificato sulla 5080. Finora la regola era **non toccarlo**:
può servire da base o da riferimento, ma modificarlo richiede il sì di Pietro.

## Cosa serve a questo progetto
| Voce | Requisito |
|---|---|
| Python | 3.11 |
| torch | 2.13.0+cu130, da `https://download.pytorch.org/whl/cu130`. Unica build verificata sulla 5080 (`sm_120`) |
| Librerie | numpy, scipy, pandas, matplotlib, pyyaml, tqdm, mne, scikit-learn, nibabel, joblib, pytest |
| Solo test | pybv (senza, un test viene saltato; manca in `envs/wholebrain.yml`) |
| Solo presentazione | Pillow |
| Comodità | ipython |

- File attuale: `envs/wholebrain.yml`. Il commento in testa ("niente torch") è superato. `requirements.txt` è la lista per pip.
- Nessuna versione fissata oltre a Python e torch.
- `envs/export_tmp.yml` (Python 3.10, VTK 9.3.1, enigmatoolbox, brainspace) **non va unito**: serve una volta per esportare
  l'anatomia in `data/external/`, poi si elimina.

## Memoria di calcolo
- GPU: circa 3,3 GB per un fit a 68 regioni (Jacobiana lotto 64, misurato su T4).
- RAM: circa 5 GB per soggetto durante la pulizia di LEMON.

## Dati (candidati alla cartella comune)
| Dati | Dove li cerca il progetto | Dimensione |
|---|---|---|
| LEMON raw, 143 giovani | `data/raw/lemon/` | circa 92 GB |
| ENIGMA esportato + anatomia derivata | `data/external/` | piccola |
| `fsaverage` di MNE | `~/mne_data` (già comune a tutti) | circa 760 MB |

I percorsi si cambiano in `configs/pipeline.yaml` (`dati.lemon_radice`, `anatomia.radice`; vanno bene anche assoluti) oppure
con un collegamento simbolico. Cambiare `pipeline.yaml` può aprire una nuova cartella di risultati.
Se Dense-hvEEGNet usa EEG, controllare se può usare la stessa copia di LEMON.

## Dopo ogni modifica all'ambiente, qui deve passare
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
python -m pytest -q
python esegui.py --prova
```
