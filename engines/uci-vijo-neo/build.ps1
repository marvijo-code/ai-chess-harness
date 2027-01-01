$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir = Join-Path $Root "bin"
$OutExe = Join-Path $BinDir "uci-vijo-neo.exe"
if (-not (Test-Path $BinDir)) {
    New-Item -ItemType Directory -Path $BinDir | Out-Null
}

$Sources = @(
    "src/bitboard.cpp",
    "src/zobrist.cpp",
    "src/position.cpp",
    "src/movegen.cpp",
    "src/tt.cpp",
    "src/eval.cpp",
    "src/nnue.cpp",
    "src/search.cpp",
    "src/uci.cpp",
    "src/main.cpp"
) | ForEach-Object { Join-Path $Root $_ }

$gpp = Get-Command g++ -ErrorAction SilentlyContinue
if ($gpp) {
    & $gpp.Source -O3 -std=c++20 -march=native -flto -pthread -Wall -Wextra @Sources -lpsapi -o $OutExe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Built $OutExe with g++"
    exit 0
}

$cl = Get-Command cl.exe -ErrorAction SilentlyContinue
if ($cl) {
    & $cl.Source /nologo /O2 /GL /std:c++20 /EHsc /W4 /Fe:$OutExe @Sources psapi.lib /link /LTCG
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Root "*.obj")
    Write-Host "Built $OutExe with MSVC"
    exit 0
}

throw "Neither g++ nor cl.exe found on PATH."
