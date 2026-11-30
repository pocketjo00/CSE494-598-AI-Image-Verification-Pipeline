param([string]$PipelinePath)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($PipelinePath) {
 $claims=Get-ChildItem -LiteralPath (Join-Path $PipelinePath 'runs\claims') -Recurse -File -Filter 'claim_model.joblib' | Sort-Object FullName
 if ($claims.Count -gt 0) { Copy-Item -LiteralPath $claims[-1].FullName -Destination (Join-Path $PSScriptRoot 'models\claim_model.joblib') }
}
New-Item -ItemType Directory -Force .runtime | Out-Null
$env:TEMP=Join-Path $PSScriptRoot '.runtime'
$env:TMP=$env:TEMP
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment setup failed' }
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $python -m pip install -r requirements-web.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $python prepare_models.py
if ($LASTEXITCODE -ne 0) { throw 'CLIP preparation failed. Check network access and server logs.' }
Write-Output 'Ready. Run .\start.ps1 and open http://127.0.0.1:8000'
