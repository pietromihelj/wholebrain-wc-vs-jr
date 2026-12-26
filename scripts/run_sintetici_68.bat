@echo off
REM Lancia in sequenza i run sintetici a 68 regioni (WC poi JR). Salva risultati parziali dopo ogni passo in results/runs/<nome>/.
REM Uso: doppio clic, oppure  scripts\run_sintetici_68.bat   (log in results/runs/<nome>.log)
cd /d "%~dp0.."
if not exist results\runs mkdir results\runs
.venv\Scripts\python.exe scripts\06_fit_baseline.py --source synthetic --model wc --n 68 --sim-T 120 --workers 10 --maxiter 20 --popsize 8 --name sint_wc68 > results\runs\sint_wc68.log 2>&1
.venv\Scripts\python.exe scripts\06_fit_baseline.py --source synthetic --model jr --n 68 --sim-T 120 --workers 10 --maxiter 20 --popsize 8 --name sint_jr68 > results\runs\sint_jr68.log 2>&1
