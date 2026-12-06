@echo off
REM Runs ptm_burnin.py with the given arguments, e.g.: run.bat --gpu 0
cd /d "%~dp0"
python "%~dp0ptm_burnin.py" %*
pause
