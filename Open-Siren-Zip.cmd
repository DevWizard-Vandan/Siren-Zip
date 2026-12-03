@echo off
setlocal
pushd "%~dp0"
set "SIREN_WINDOWED="
if exist ".venv\Scripts\pythonw.exe" set "SIREN_WINDOWED=%~dp0.venv\Scripts\pythonw.exe"
if not defined SIREN_WINDOWED (
    for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do if exist "%%~dpPpythonw.exe" set "SIREN_WINDOWED=%%~dpPpythonw.exe"
)
if not defined SIREN_WINDOWED (
    for /f "delims=" %%P in ('py -3.11 -c "import sys; print(sys.executable)" 2^>nul') do if exist "%%~dpPpythonw.exe" set "SIREN_WINDOWED=%%~dpPpythonw.exe"
)
if not defined SIREN_WINDOWED (
    echo Python 3.11 was not found. Install the project dependencies in .venv or add Python to PATH.
    pause
    popd
    exit /b 1
)
start "" "%SIREN_WINDOWED%" "%~dp0scripts\launch_vlc.py" %*
popd
