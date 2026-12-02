@echo off
rem One-time setup: creates a private Python environment in .venv and installs dependencies.
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10+ required'" || (
  echo Python 3.10 or newer is required. Install it from https://www.python.org/downloads/ and tick "Add to PATH".
  pause & exit /b 1
)
%PY% -m venv .venv || (echo Could not create the virtual environment. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || (echo Installing dependencies failed. & pause & exit /b 1)
echo.
echo Done. Start the app with run.bat
pause
