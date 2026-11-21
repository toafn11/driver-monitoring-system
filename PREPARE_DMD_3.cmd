@echo off
cd /d "%~dp0"
"%~dp0.venv-review\Scripts\python.exe" -u "%~dp0prepare_dmd.py" --part 3 --zip
pause
