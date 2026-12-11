param(
    [ValidateSet('start', 'stop', 'status', 'logs', 'sync')]
    [string]$Action = 'status',
    [string]$VerasistServer = 'verasist-server'
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $composeArgs = @('compose', '-f', 'compose.cuda.yaml', '-f', 'compose.local.yaml')
    switch ($Action) {
        'start' {
            if (Select-String -LiteralPath '.env' -Pattern '^WHISPER_TRANSFORMERS_URL=.' -Quiet) {
                & (Join-Path $PSScriptRoot 'transformers-stt-service.ps1') -Action start
            }
            if (Select-String -LiteralPath '.env' -Pattern '^POCKET_TTS_URL=.' -Quiet) {
                & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action start
            }
            if (Select-String -LiteralPath '.env' -Pattern '^TRENDYOL_TTS_URL=.' -Quiet) {
                & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action start -Engine trendyol
            }
            foreach ($engine in @('anka','freya')) {
                if (Select-String -LiteralPath '.env' -Pattern ('^' + $engine.ToUpper() + '_TTS_URL=.') -Quiet) {
                    & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action start -Engine $engine
                }
            }
            & docker @composeArgs up -d --no-build
            if ($LASTEXITCODE -ne 0) { throw "Docker command failed ($LASTEXITCODE)" }
            & (Join-Path $PSScriptRoot 'warm-verasist-whisper.ps1')
            & (Join-Path $PSScriptRoot 'sync-verasist.ps1') -Server $VerasistServer
        }
        'sync' {
            if (Select-String -LiteralPath '.env' -Pattern '^POCKET_TTS_URL=.' -Quiet) {
                & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action start
            }
            foreach ($engine in @('trendyol','anka','freya')) {
                if (Select-String -LiteralPath '.env' -Pattern ('^' + $engine.ToUpper() + '_TTS_URL=.') -Quiet) {
                    & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action start -Engine $engine
                }
            }
            & (Join-Path $PSScriptRoot 'warm-verasist-whisper.ps1')
            & (Join-Path $PSScriptRoot 'sync-verasist.ps1') -Server $VerasistServer
        }
        'stop' {
            & docker @composeArgs down
            & (Join-Path $PSScriptRoot 'transformers-stt-service.ps1') -Action stop
            & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action stop
            & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action stop -Engine trendyol
            foreach ($engine in @('anka','freya')) {
                & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action stop -Engine $engine
            }
        }
        'status' {
            & docker @composeArgs ps
            & (Join-Path $PSScriptRoot 'transformers-stt-service.ps1') -Action status
            & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action status
            & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action status -Engine trendyol
            foreach ($engine in @('anka','freya')) {
                & (Join-Path $PSScriptRoot 'pocket-service.ps1') -Action status -Engine $engine
            }
            $tunnelUrl = & (Join-Path $PSScriptRoot 'get-tunnel-url.ps1')
            Write-Output ("API base URL: " + $tunnelUrl + '/v1')
        }
        'logs' { & docker @composeArgs logs --tail 80 }
    }
    if ($LASTEXITCODE -ne 0) { throw "Docker command failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
