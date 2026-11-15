@echo off
REM Run Real-Time Camera - Playing Card Recognition

echo ========================================
echo  Playing Card Recognition - Camera App
echo ========================================
echo.

cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    if errorlevel 1 (
        echo [ERROR] Failed to activate virtual environment.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment activated
) else (
    echo [INFO] No local .venv found; using system Python.
)

echo.
echo Controls:
echo   Press 'q' to quit
echo   Press 's' to save current frame
echo   Press 'f' to toggle detection mode
echo ========================================
echo.

python camera_simple.py

echo.
echo ========================================
echo Program ended
echo ========================================
pause
