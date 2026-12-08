@echo off
rem The stratanet command (docs/POOLS.md): joins this PC to a pool and runs the rest of Strata, from any folder.
rem   stratanet join strata-net:...    stratanet status    stratanet update    stratanet --help
setlocal
set "PYTHONUTF8=1"
set "STRATANET_COMMAND=1"
set "T=%~dp0terminal"
if exist "%T%\python\python.exe" goto bundled
if exist "%T%\.venv\Scripts\python.exe" goto run
echo stratanet: Strata-Net is not set up on this PC yet (no Python in %T%\.venv): run START-HERE.bat in %~dp0 first, then run this again. 1>&2
exit /b 1

:bundled
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
(
  "%T%\python\python.exe" "%T%\tools\strata_net_join.py" %*
  call exit /b %%errorlevel%%
)

:run
(
  "%T%\.venv\Scripts\python.exe" "%T%\tools\strata_net_join.py" %*
  call exit /b %%errorlevel%%
)
