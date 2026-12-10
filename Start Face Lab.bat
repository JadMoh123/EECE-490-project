@echo off
rem Double-click to open the Face Recognition Lab app.
rem First time on a computer it installs everything automatically (needs Python 3 and internet).
cd /d "%~dp0"
set "PYW="
if exist ".venv\Scripts\pythonw.exe" set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not defined PYW if exist "%USERPROFILE%\.venvs\eece490\Scripts\pythonw.exe" set "PYW=%USERPROFILE%\.venvs\eece490\Scripts\pythonw.exe"
if defined PYW goto launch

echo ============================================================
echo  First time on this computer - installing everything.
echo  This takes about 5 to 15 minutes. Keep this window open.
echo ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
if errorlevel 1 goto failed
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" goto failed

:launch
start "" "%PYW%" "%~dp0start here.py"
exit /b 0

:failed
echo.
echo Setup did not finish - read the message above.
echo If it says Python is missing: install Python 3 from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH"), then double-click Start Face Lab.bat again.
pause
exit /b 1
