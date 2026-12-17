@echo off
cd /d "%~dp0"
echo ==============================================
echo   AppVerify - one-time setup
echo ==============================================
python --version
if errorlevel 1 (
  echo.
  echo Python was not found. Install Python 3.10 or newer from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation. Then run setup.bat again.
  pause
  exit /b 1
)
python -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 (
  echo.
  echo INSTALL FAILED - read the error above. If it says "No space left on device", free disk space and run setup.bat again.
  pause
  exit /b 1
)
echo.
echo Setup complete. Now double-click run.bat
pause
