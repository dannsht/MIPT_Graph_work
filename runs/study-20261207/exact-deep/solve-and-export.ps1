$ErrorActionPreference = 'Stop'
$repository = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$run = Join-Path $PSScriptRoot 'run'
$python = Join-Path $repository '.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path $repository 'reports/extension/delivery-v2/src'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

& $python -m copsrobbers solve --run-dir $run --resume
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python -m copsrobbers export --run-dir $run --output (Join-Path $run 'data')
exit $LASTEXITCODE
