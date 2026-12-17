$ErrorActionPreference = 'Stop'
$recordPath = Join-Path $PSScriptRoot 'var/services.json'
if (-not (Test-Path -LiteralPath $recordPath)) { Write-Host 'No recorded services.'; return }
$record = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json
foreach ($serviceId in @($record.web, $record.worker)) {
    $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$serviceId" -ErrorAction SilentlyContinue
    if ($processInfo -and $processInfo.CommandLine -and $processInfo.CommandLine.Contains($PSScriptRoot) -and $processInfo.CommandLine.Contains('manage.py')) {
        foreach ($childInfo in @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$serviceId" -ErrorAction SilentlyContinue)) {
            if ($childInfo.CommandLine -and $childInfo.CommandLine.Contains($PSScriptRoot) -and $childInfo.CommandLine.Contains('manage.py')) {
                Stop-Process -Id $childInfo.ProcessId -ErrorAction SilentlyContinue
            }
        }
        Stop-Process -Id $serviceId
    }
}
Write-Host 'Stopped the recorded AuditSTEM web and worker processes.'
