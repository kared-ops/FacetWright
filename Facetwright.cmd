@echo off
rem Facetwright launcher - starts the bundled (signed) Python with the GUI.
rem Paths are relative to this file, so the folder can live anywhere.
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
set "QT_PLUGIN_PATH="
set "QT_QPA_PLATFORM_PLUGIN_PATH="
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%~dp0runtime\bin\pythonw.exe" (
    echo The app folder is incomplete - runtime\bin\pythonw.exe is missing.
    pause
    exit /b 1
)
start "" /D "%~dp0app" "%~dp0runtime\bin\pythonw.exe" -I -B -X utf8 "%~dp0app\stl2step_gui.py"
