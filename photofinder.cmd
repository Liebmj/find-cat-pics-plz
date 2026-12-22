@echo off
rem Runs the photo finder, installing what it needs first. Everything goes in .local and .venv here.
setlocal
set "UV_INSTALL_DIR=%~dp0.local\uv"
set "UV_CACHE_DIR=%~dp0.local\cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0.local\python"
set "UV_PYTHON_BIN_DIR=%~dp0.local\bin"
set "UV_PROJECT_ENVIRONMENT=%~dp0.venv"
set "TORCH_HOME=%~dp0.local\models"
set "UV_MANAGED_PYTHON=1"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_NO_MODIFY_PATH=1"

if not exist "%UV_INSTALL_DIR%\uv.exe" (
    echo First run: downloading Python and the other parts needed, about 3 GB. This happens only once.
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/0.13.5/install.ps1 | iex"
)
if not exist "%UV_INSTALL_DIR%\uv.exe" (
    echo Setup could not download the installer. Check the internet connection and try again.
    exit /b 1
)
"%UV_INSTALL_DIR%\uv.exe" run --project "%~dp0." --locked python "%~dp0photofinder.py" %*
