@echo off
cd /d "%~dp0"
echo ==============================================
echo   AppVerify is starting...
echo   Open http://localhost:8000 in your browser
echo   Keep this window open. Close it to stop the app.
echo ==============================================
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8000"
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
echo.
echo The app stopped. If you see an error above, run setup.bat first.
pause
