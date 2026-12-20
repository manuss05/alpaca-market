@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title Alpaca ML Weekly Lab - Dashboard Web

:: Cambiar automaticamente a la carpeta del proyecto (funciona incluso desde un acceso directo en el Escritorio)
cd /d "%~dp0"

echo ============================================================================
echo   ALPACA ML WEEKLY LAB - INICIANDO DASHBOARD INTERACTIVO
echo   Abriendo interfaz web en http://localhost:8501 ...
echo   (Cierra esta ventana cuando termines de usar el Dashboard)
echo ============================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run.py
) else (
    python run.py
)

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Hubo un problema al iniciar el Dashboard.
    pause
)
