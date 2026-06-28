@echo off
setlocal
cd /d "%~dp0"

set "BASE_PYTHON=python"
if exist "%USERPROFILE%\anaconda3\python.exe" (
  set "BASE_PYTHON=%USERPROFILE%\anaconda3\python.exe"
)

if exist ".venv\Scripts\python.exe" (
  set "PYTHON=.venv\Scripts\python.exe"
  goto :check_dependencies
)

"%BASE_PYTHON%" -c "import flask, ultralytics, cv2, openpyxl, numpy, PIL" >nul 2>&1
if not errorlevel 1 (
  set "PYTHON=%BASE_PYTHON%"
  goto :start_server
)

echo Creating the local Python environment...
"%BASE_PYTHON%" -m venv .venv
if errorlevel 1 goto :error
set "PYTHON=.venv\Scripts\python.exe"

:check_dependencies
"%PYTHON%" -c "import flask, ultralytics, cv2, openpyxl, numpy, PIL" >nul 2>&1
if errorlevel 1 (
  echo Installing project dependencies. The first run may take several minutes...
  "%PYTHON%" -m pip install -r requirements.txt
  if errorlevel 1 goto :error
)

:start_server
if not exist "models\best.pt" (
  echo.
  echo WARNING: models\best.pt is missing.
  echo The page will still open and show all registered models as unavailable.
  echo Place model weights in: %CD%\models\
  echo.
)

start "YOLO26 Flask Server" "%PYTHON%" app.py
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:5000"
exit /b 0

:error
echo.
echo Failed to start the project. Check Python and network availability.
pause
exit /b 1
