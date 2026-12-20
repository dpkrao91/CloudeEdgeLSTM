@echo off
REM ---------------------------------------------------------------------------
REM  Start a local Jupyter runtime that Google Colab can connect to
REM  (Colab: Connect -> "Connect to a local runtime" -> paste the URL printed below).
REM  Double-click this file, or run it from a Command Prompt.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0\..\.."
echo Repository: %CD%

where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo Python was not found. Install Python 3.10-3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation, then run this file again.
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating Python environment in .venv ...
  python -m venv .venv || (echo Could not create the environment & pause & exit /b 1)
)
call .venv\Scripts\activate.bat

if not exist .venv\installed.flag (
  echo Installing packages (first run only, several minutes) ...
  python -m pip install --upgrade pip
  pip install torch --index-url https://download.pytorch.org/whl/cpu || (echo torch install failed & pause & exit /b 1)
  pip install -r requirements.txt notebook || (echo package install failed & pause & exit /b 1)
  echo ok> .venv\installed.flag
)

echo.
echo ===========================================================================
echo  Leave this window OPEN while the experiments run.
echo  Copy the URL that starts with  http://localhost:8888/?token=...
echo  In Colab: Connect (top right, arrow) -^> Connect to a local runtime -^> paste.
echo ===========================================================================
echo.
jupyter notebook --no-browser --port=8888 ^
  --NotebookApp.allow_origin=https://colab.research.google.com --NotebookApp.port_retries=0 --NotebookApp.allow_credentials=True ^
  --ServerApp.allow_origin=https://colab.research.google.com --ServerApp.port_retries=0 --ServerApp.allow_credentials=True
pause
