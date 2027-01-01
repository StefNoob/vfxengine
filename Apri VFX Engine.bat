@echo off
title VFX Engine - chiudi questa finestra per fermarlo
cd /d "%~dp0"

if not exist "target\release\vfxengine.exe" (
    echo vfxengine.exe non trovato. Compila prima con: cargo build --release
    pause
    exit /b 1
)

"target\release\vfxengine.exe" preview --dir takes --open
if errorlevel 1 (
    echo.
    echo Avvio fallito. Forse e' gia' aperto: prova http://127.0.0.1:7860/
    pause
)
