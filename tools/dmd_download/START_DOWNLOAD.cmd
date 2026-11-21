@echo off
cd /d "%~dp0"
"D:\hard\driver_monitoring\.venv-review\Scripts\python.exe" -u "%~dp0download_dmd.py" --root "E:\dataset"
echo.
echo Finished or stopped. See E:\dataset\download_dmd.log
pause
