@echo off
REM Quick Start Menu - Playing Card Recognition
title Playing Card Recognition - Quick Start

:menu
cls
echo ============================================================
echo   PLAYING CARD RECOGNITION - QUICK START
echo ============================================================
echo.
echo   1. Run Camera (Real-time Detection)
echo   2. Test with Dataset Images
echo   3. Quick Model Test
echo   4. Train Model
echo   5. Download Dataset
echo.
echo   Q. Quit
echo.
echo ============================================================
echo.

set /p choice="Enter your choice: "

if /i "%choice%"=="1" goto camera
if /i "%choice%"=="2" goto test_real
if /i "%choice%"=="3" goto test_quick
if /i "%choice%"=="4" goto train
if /i "%choice%"=="5" goto download
if /i "%choice%"=="Q" goto quit

echo Invalid choice. Please try again.
timeout /t 2 > nul
goto menu

:activate_env
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    echo [INFO] No local .venv found; using system Python.
)
exit /b 0

:camera
cls
echo ========================================
echo  Starting Camera App...
echo ========================================
echo.
call :activate_env
python camera_simple.py
echo.
pause
goto menu

:test_real
cls
echo ========================================
echo  Testing with Dataset Images...
echo ========================================
echo.
call :activate_env
python diagnostics\test_real_image.py
echo.
pause
goto menu

:test_quick
cls
echo ========================================
echo  Quick Model Test...
echo ========================================
echo.
call :activate_env
python diagnostics\quick_model_test.py
echo.
pause
goto menu

:train
cls
echo ========================================
echo  Training Model...
echo ========================================
echo.
set /p confirm="Training takes ~2-3 hours on CPU. Continue? (Y/N): "
if /i not "%confirm%"=="Y" goto menu
echo.
call :activate_env
python train_cnn_model.py
echo.
pause
goto menu

:download
cls
echo ========================================
echo  Download Dataset...
echo ========================================
echo.
call :activate_env
python download_dataset.py
echo.
pause
goto menu

:quit
cls
echo.
echo Exiting Playing Card Recognition.
echo.
timeout /t 1 > nul
exit
