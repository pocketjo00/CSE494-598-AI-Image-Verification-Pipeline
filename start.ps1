$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python='python' }
& $python -m uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
