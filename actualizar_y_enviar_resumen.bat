@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title Alpaca ML Weekly Lab - Vigilancia ML, Informes y Correo Top 5

:: Cambiar automaticamente a la carpeta del proyecto (funciona incluso desde un acceso directo en el Escritorio)
cd /d "%~dp0"

echo ============================================================================
echo   ALPACA ML WEEKLY LAB - CICLO AUTOMATICO DE VIGILANCIA Y RESUMEN TOP 5
echo ============================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run.py --monitor --send-email
) else (
    python run.py --monitor --send-email
)

echo.
echo ============================================================================
echo   Proceso finalizado. Puedes cerrar esta ventana o pulsar cualquier tecla.
echo ============================================================================
pause
