@echo off
rem The stratanet command (docs/POOLS.md): joins this PC to a pool and runs the rest of Strata, from any folder.
rem   stratanet join strata-net:...    stratanet status    stratanet update    stratanet --help
rem On a PC with no Python environment yet, join runs START-HERE.bat --member first.
setlocal
set "PYTHONUTF8=1"
set "STRATANET_COMMAND=1"
set "T=%~dp0terminal"
set "PY=%T%\.venv\Scripts\python.exe"
if exist "%T%\python\python.exe" goto bundled
if exist "%PY%" goto run
set "FIRST=%~1"
if /i "%FIRST%"=="join" goto first
if /i "%FIRST:~0,11%"=="strata-net:" goto first
echo stratanet: Strata-Net is not set up on this PC yet (no Python in "%T%\.venv"): run stratanet join with the pool owner's line, or START-HERE.bat in "%~dp0". 1>&2
exit /b 1

:first
echo(%*| findstr /i /c:"--dry-run" >nul
if errorlevel 1 goto install
echo stratanet (dry run): make the Python environment in "%T%\.venv" with START-HERE.bat, then join
exit /b 0

:install
echo stratanet: first join on this PC: making the Python environment in "%T%\.venv" with START-HERE.bat
call "%~dp0START-HERE.bat" --member %* <nul
exit /b %errorlevel%

:bundled
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "PY=%T%\python\python.exe"

:run
"%PY%" "%T%\tools\strata_net_join.py" %* & call exit /b %%errorlevel%%
