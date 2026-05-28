@echo off
echo ============================================================
echo  Bullish Breakout Stock Screener  (Alpaca Edition)
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.10+ and add to PATH.
    pause
    exit /b 1
)

REM Check keys are configured in config.json
findstr /C:"YOUR_API_KEY_HERE" config.json >nul
if not errorlevel 1 (
    echo *** SETUP REQUIRED ***
    echo.
    echo Alpaca API keys not configured.
    echo Edit config.json and replace the placeholder values under "alpaca":
    echo   api_key    - from https://alpaca.markets ^(paper-trading keys work^)
    echo   secret_key - from https://alpaca.markets
    echo.
    notepad config.json
    pause
    exit /b 1
)

REM Install / upgrade dependencies
echo Installing dependencies...
pip install -r requirements.txt -q

echo.
echo Starting server...
echo Dashboard: http://localhost:5000
echo First screen takes 3-8 minutes (scanning all US stocks via Alpaca).
echo Press Ctrl+C to stop.
echo.

REM Open browser after 4 seconds
start "" /b cmd /c "timeout /t 4 /nobreak >nul && start http://localhost:5000"

python server.py

pause
