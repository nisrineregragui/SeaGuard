@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto fin
)
if not exist ".venv\installed-live.txt" (
    ".venv\Scripts\python.exe" -m pip install -r requirements-live.txt
    if errorlevel 1 goto fin
    echo OK > ".venv\installed-live.txt"
)
choice /c DL /m "D pour la demo enregistree, L pour le direct AISStream"
if errorlevel 2 (
    ".venv\Scripts\python.exe" demarrer.py --live
) else (
    ".venv\Scripts\python.exe" demarrer.py
)
:fin
pause
