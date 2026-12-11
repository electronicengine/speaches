param([ValidateSet('start','stop','status')][string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $root '.transformers-stt-runtime'
$script = Join-Path $PSScriptRoot 'transformers_stt_server.py'
$python = 'H:\workspace\whisper-train\.venv\Scripts\python.exe'
$keyLine = Get-Content (Join-Path $root '.env') | Where-Object { $_ -match '^API_KEY=.' } | Select-Object -First 1
if (-not $keyLine) { throw 'API_KEY is missing' }
$headers = @{ Authorization = 'Bearer ' + $keyLine.Substring(8).Trim().Trim('"',"'") }
function Get-Health {
    try { return Invoke-RestMethod 'http://127.0.0.1:8012/health' -Headers $headers -TimeoutSec 2 } catch { return $null }
}
$health = Get-Health
if ($Action -eq 'stop') {
    if (Test-Path (Join-Path $runtime 'worker.pid')) {
        $workerId = [int](Get-Content (Join-Path $runtime 'worker.pid'))
        $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$workerId"
        if ($worker -and $worker.CommandLine.Contains($script)) {
            & taskkill /PID $workerId /T /F | Out-Null
            if ($LASTEXITCODE -ne 0) { throw 'Could not stop the Transformers worker' }
        }
    }
    Write-Output 'Transformers STT stopped'
    return
}
if ($health) { Write-Output ('Transformers STT ready: ' + $health.model); return }
if ($Action -eq 'status') { Write-Output 'Transformers STT unavailable'; return }
if (Test-Path (Join-Path $runtime 'worker.pid')) {
    $workerId = [int](Get-Content (Join-Path $runtime 'worker.pid'))
    $candidate = Get-CimInstance Win32_Process -Filter "ProcessId=$workerId"
    if ($candidate -and $candidate.CommandLine.Contains($script)) {
        throw 'Transformers STT is still starting; inspect .transformers-stt-runtime logs'
    }
}
New-Item -ItemType Directory -Force $runtime | Out-Null
$process = Start-Process -FilePath $python -ArgumentList @('-u', ('"' + $script + '"')) -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtime 'stdout.log') -RedirectStandardError (Join-Path $runtime 'stderr.log') -PassThru
$process.Id | Set-Content (Join-Path $runtime 'worker.pid')
for ($attempt = 0; $attempt -lt 180; $attempt++) {
    $health = Get-Health
    if ($health) { Write-Output ('Transformers STT ready: ' + $health.model); return }
    if ($process.HasExited) { throw 'Transformers STT exited; inspect .transformers-stt-runtime/stderr.log' }
    Start-Sleep -Seconds 1
}
throw 'Transformers STT startup timed out; inspect .transformers-stt-runtime/stderr.log'
