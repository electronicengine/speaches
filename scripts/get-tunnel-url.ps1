$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$composeArgs = @('compose', '-f', (Join-Path $projectRoot 'compose.cuda.yaml'), '-f', (Join-Path $projectRoot 'compose.local.yaml'))
$containerId = & docker @composeArgs ps -q tunnel
if ($LASTEXITCODE -ne 0 -or -not $containerId) { throw 'Cloudflare tunnel container is not running' }
$startedAt = & docker inspect --format '{{.State.StartedAt}}' $containerId
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect the tunnel start time' }
# Only inspect the current run. Old request errors can contain an expired URL,
# and a long-running tunnel can push its startup URL outside a fixed log tail.
$logs = & docker @composeArgs logs --no-color --since $startedAt tunnel 2>&1
if ($LASTEXITCODE -ne 0) { throw 'Cannot read tunnel logs' }
$urls = [regex]::Matches(($logs -join "`n"), 'https://[a-z0-9-]+\.trycloudflare\.com(?=\s*\|)')
if ($urls.Count -eq 0) { throw 'The current tunnel URL is not ready yet' }
Write-Output $urls[$urls.Count - 1].Value
