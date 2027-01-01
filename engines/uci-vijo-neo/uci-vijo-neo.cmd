@echo off
setlocal
set "DIR=%~dp0"
set "BIN=%DIR%bin\uci-vijo-neo.exe"
if not exist "%BIN%" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%DIR%build.ps1" >nul
    if errorlevel 1 exit /b %errorlevel%
)
"%BIN%" %*
