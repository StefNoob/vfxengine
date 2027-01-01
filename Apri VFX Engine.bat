@echo off
setlocal
title VFX Engine - chiudi questa finestra per fermarlo
cd /d "%~dp0"

set "VFX_BIN="
if exist "%~dp0vfxengine.exe" set "VFX_BIN=%~dp0vfxengine.exe"
if not defined VFX_BIN if exist "%~dp0target\release\vfxengine.exe" set "VFX_BIN=%~dp0target\release\vfxengine.exe"
if not defined VFX_BIN (
    for /f "delims=" %%i in ('where vfxengine.exe 2^>nul') do if not defined VFX_BIN set "VFX_BIN=%%i"
)

if not defined VFX_BIN (
    echo vfxengine.exe non trovato.
    echo Installalo con:
    echo   irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 ^| iex
    echo oppure compila da sorgente con: cargo build --release
    pause
    exit /b 1
)

"%VFX_BIN%" preview --dir "%~dp0takes" --open
if errorlevel 1 (
    echo.
    echo Avvio fallito. Controlla l'errore qui sopra o lancia: vfxengine doctor
    pause
)
