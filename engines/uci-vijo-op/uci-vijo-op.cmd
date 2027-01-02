@echo off
rem Starts a built engine. Build once with: cargo build --release
setlocal
set "HERE=%~dp0"
if defined UCI_VIJO_OP_BIN if exist "%UCI_VIJO_OP_BIN%" (
  "%UCI_VIJO_OP_BIN%" %*
  exit /b
)
if exist "%HERE%bin\uci-vijo-op.exe" (
  "%HERE%bin\uci-vijo-op.exe" %*
  exit /b
)
if exist "%HERE%target\release\uci-vijo-op.exe" (
  "%HERE%target\release\uci-vijo-op.exe" %*
  exit /b
)
if defined CARGO_TARGET_DIR if exist "%CARGO_TARGET_DIR%\release\uci-vijo-op.exe" (
  "%CARGO_TARGET_DIR%\release\uci-vijo-op.exe" %*
  exit /b
)
echo uci-vijo-op is not built. Run: cargo build --release 1>&2
exit /b 1
