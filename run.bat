@echo off
REM Vocal & Lyrics Extractor launcher (Windows)
cd /d "%~dp0"
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ffmpeg not found. Install it with:  winget install Gyan.FFmpeg   then open a NEW terminal and run this again.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment ^(first run only^)...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist .venv\installed3.ok (
  echo Installing dependencies ^(first run only, 1-3 GB^)...
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)
  echo ok> .venv\installed3.ok
)
if not exist .venv\installed-translate.ok (
  echo Installing the optional word-translation add-on...
  .venv\Scripts\python -m pip install -r requirements-translate.txt && echo ok> .venv\installed-translate.ok || echo Translation add-on did not install; everything else works.
)
if "%PORT%"=="" set PORT=5050
start "" http://localhost:%PORT%
.venv\Scripts\python app.py
pause
