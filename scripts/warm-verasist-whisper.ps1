$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
if (Select-String -LiteralPath (Join-Path $projectRoot '.env') -Pattern '^WHISPER_TRANSFORMERS_URL=.' -Quiet) {
    & (Join-Path $PSScriptRoot 'transformers-stt-service.ps1') -Action start
    return
}
$keyLine = Get-Content (Join-Path $projectRoot '.env') | Where-Object { $_ -match '^API_KEY=.' } | Select-Object -First 1
if (-not $keyLine) { throw 'API_KEY is missing from .env' }
$headers = @{ Authorization = 'Bearer ' + $keyLine.Substring(8) }
$modelId = 'yusufblbl/faster-whisper-large-v3-turbo-turkish-verasist'
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Method Post -Headers $headers -Uri ("http://127.0.0.1:8000/api/ps/" + $modelId) -TimeoutSec 60
        if ($response.StatusCode -eq 201) { Write-Output 'Verasist Whisper loaded on GPU'; return }
    } catch {
        if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 409) {
            Write-Output 'Verasist Whisper already loaded on GPU'
            return
        }
        if ($attempt -eq 59) { throw }
        Start-Sleep -Seconds 2
    }
}
