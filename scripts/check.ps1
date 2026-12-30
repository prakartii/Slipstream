# Runs the same gates as CI on Windows. Usage: scripts\check.ps1
# The race detector needs a 64-bit mingw-w64 GCC; set $env:CC if it is not on PATH.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

function Invoke-Step {
    param([string[]]$Command)
    $exe, $rest = $Command
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "failed: $($Command -join ' ')" }
}

$unformatted = gofmt -l .
if ($unformatted) { throw "gofmt needed on: $unformatted" }

$env:CGO_ENABLED = '1'
Invoke-Step 'go', 'build', './...'
Invoke-Step 'go', 'vet', './...'
Invoke-Step 'go', 'run', 'honnef.co/go/tools/cmd/staticcheck@v0.8.2', './...'
Invoke-Step 'go', 'test', '-race', './...'
