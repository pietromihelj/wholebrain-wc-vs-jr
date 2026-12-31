"""Impacchetta il progetto in un unico file da caricare su Colab: `python prove/crea_colab.py` -> prove/colab_prova.py.

Su Colab (con la GPU scelta in Runtime > Cambia tipo di runtime):
    %run colab_prova.py
"""
import base64
import io
import zipfile
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
DENTRO = ["src/**/*.py", "scripts/*.py", "configs/*", "tests/*.py", "tests/*.npz", "prove/prova_gpu.py", "esegui.py",
          "monitor.py", "pytest.ini"]

CORPO = r'''
import base64, io, shutil, subprocess, sys, time, zipfile
from pathlib import Path

W = Path("/content/wb") if Path("/content").exists() else Path.cwd() / "wb_prova"
shutil.rmtree(W, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PACCHETTO))).extractall(W)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mne", "pybv", "scikit-learn", "pytest"])
import torch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NESSUNA")

ESITI = []


def sezione(titolo, comando):
    print("\n" + "=" * 20, titolo, flush=True)
    t0 = time.time()
    p = subprocess.Popen(comando, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    righe = []
    for riga in p.stdout:
        righe.append(riga)
        print(riga, end="", flush=True)
    p.wait()
    with open(W / "uscita.txt", "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 20 + " " + titolo + "\n" + "".join(righe))
    ESITI.append((titolo, "OK" if p.returncode == 0 else "FALLITA", time.time() - t0))


py = sys.executable
sezione("1. modello e fit (test)", [py, "-m", "pytest", "-q", "-m", "not slow", "tests/test_modello.py", "tests/test_lm.py"])
sezione("2. pipeline intera in miniatura sulla GPU, 2 fit in parallelo",
        [py, "-m", "pytest", "-q", "-x", "tests/test_pipeline.py", "--basetemp", str(W / "tmp")])

# 3. beta per tipi e per connessione: un fit minuscolo ciascuno
import yaml
for modo in ("tipi", "connessione", "mittente_ricevente"):
    cfg = yaml.safe_load((W / "configs/pipeline.yaml").read_text(encoding="utf-8"))
    cfg["prova"]["nome"] = "beta_" + modo
    cfg["prova"]["nodi"] = ["wc"]
    cfg["prova"]["modello"] = {"parametri": {"beta": modo}}
    cfg["prova"]["ripetizioni"] = {"completo": 1}
    (W / "configs/beta.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sezione("3. beta " + modo, [py, "esegui.py", "configs/beta.yaml", "--prova", "--fasi", "dati", "fit"])

sezione("4. GPU: Jacobiana, solutori, velocita'", [py, "prove/prova_gpu.py", "tutto"])
sezione("5. monitor (testo)", [py, "monitor.py"])

pagine = sorted(W.glob("**/monitor/index.html"), key=lambda p: p.stat().st_mtime)
if pagine:
    cartella = max(pagine, key=lambda p: len(list(p.parent.glob("*.html")))).parent
    shutil.copy(W / "uscita.txt", cartella / "uscita.txt")
    shutil.make_archive(str(W.parent / "monitor"), "zip", cartella)
    print("\nPagine del monitor in", str(W.parent / "monitor.zip"), "(scaricarle e aprire index.html)")

riassunto = "\n".join("%-8s %5.0f s  %s" % (esito, secondi, titolo) for titolo, esito, secondi in ESITI)
print("\n" + "=" * 20, "RIASSUNTO\n" + riassunto)
print("Tutta l'uscita e' anche in", str(W / "uscita.txt"))
'''


def main():
    memoria = io.BytesIO()
    with zipfile.ZipFile(memoria, "w", zipfile.ZIP_DEFLATED) as z:
        for modello in DENTRO:
            for p in sorted(RADICE.glob(modello)):
                if p.is_file():
                    z.write(p, p.relative_to(RADICE).as_posix())
    testo = 'PACCHETTO = "%s"\n' % base64.b64encode(memoria.getvalue()).decode() + CORPO
    uscita = RADICE / "prove" / "colab_prova.py"
    uscita.write_text(testo, encoding="utf-8")
    print("scritto", uscita, "%.0f KB" % (uscita.stat().st_size / 1024))


if __name__ == "__main__":
    main()
