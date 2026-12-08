@echo off
rem Lends this PC to someone's pool: run it in this folder with the line the pool's owner sent,
rem   strata-net-join strata-net:...
rem and later "strata-net-join pause", "resume" or "leave" (docs/POOLS.md). --dry-run prints each step instead.
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if exist "terminal\setup.py" cd /d "%~dp0terminal"
if exist "python\python.exe" goto bundled
if exist ".venv\Scripts\python.exe" goto run
echo strata-net-join: Strata-Net is not set up on this PC yet (no Python in .venv): run START-HERE.bat in this folder first, then run this again.
exit /b 1

:bundled
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
"python\python.exe" tools\strata_net_join.py %*
exit /b

:run
".venv\Scripts\python.exe" tools\strata_net_join.py %*
