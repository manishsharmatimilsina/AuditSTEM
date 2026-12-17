$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$managePath = Join-Path $projectRoot 'manage.py'
$runtimePath = Join-Path $projectRoot 'var'
$listener = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($listener) { Write-Host 'Port 8000 is already in use. The existing local app may be available at http://127.0.0.1:8000'; return }
if (-not (Test-Path -LiteralPath $pythonPath)) {
    Write-Error 'Create .venv and install requirements.txt first. See README.md.'
}
New-Item -ItemType Directory -Path $runtimePath -Force | Out-Null
& $pythonPath $managePath migrate --noinput
if ($LASTEXITCODE -ne 0) { throw 'Database migration failed.' }
& $pythonPath $managePath install_demo
if ($LASTEXITCODE -ne 0) { throw 'Demo installation failed. Check that the sample data is present.' }
$workerArgs = @('-u', ('"' + $managePath + '"'), 'runworker')
$serverArgs = @('-u', ('"' + $managePath + '"'), 'runserver', '127.0.0.1:8000', '--noreload')
$workerProcess = Start-Process -FilePath $pythonPath -ArgumentList $workerArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtimePath 'worker.log') -RedirectStandardError (Join-Path $runtimePath 'worker-errors.log')
$webProcess = Start-Process -FilePath $pythonPath -ArgumentList $serverArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtimePath 'web.log') -RedirectStandardError (Join-Path $runtimePath 'web-errors.log')
@{web=$webProcess.Id; worker=$workerProcess.Id; root=$projectRoot} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimePath 'services.json')
Write-Host 'AuditSTEM is starting at http://127.0.0.1:8000'
Write-Host 'Open that address in your browser. No sign-in is needed.'
Write-Host 'Logs are in var/. Use stop.ps1 to stop these processes.'
