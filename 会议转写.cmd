@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Missing .venv. Run uv sync --locked --python 3.12 --extra mcp
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\meeting_launcher.py" %*
set "result=%errorlevel%"
if not defined AV2M_NO_PAUSE pause
exit /b %result%
