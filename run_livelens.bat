@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" app.py
    exit /b
)
echo LiveLens virtual environment not found. Set it up once from this folder:
echo   python -m venv .venv
echo   .venv\Scripts\pip install -r requirements.txt
echo   .venv\Scripts\python tools\setup_models.py
pause
