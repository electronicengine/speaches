param(
    [string]$Server = 'verasist-server',
    [string]$ApiContainer = 'verasist-api-1'
)

$ErrorActionPreference = 'Stop'
if ($ApiContainer -notmatch '^[a-zA-Z0-9_.-]+$') { throw 'Invalid API container name' }
$projectRoot = Split-Path $PSScriptRoot -Parent
$keyLine = Get-Content (Join-Path $projectRoot '.env') |
    Where-Object { $_ -match '^API_KEY=.' } | Select-Object -First 1
if (-not $keyLine) { throw 'API_KEY is missing from .env' }

$tunnelUrl = $null
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    try {
        $tunnelUrl = & (Join-Path $PSScriptRoot 'get-tunnel-url.ps1')
        if ($tunnelUrl) { break }
    } catch {
        if ($attempt -eq 29) { throw }
    }
    Start-Sleep -Seconds 2
}
if (-not $tunnelUrl) { throw 'Cloudflare tunnel URL is unavailable' }
$payload = @{ url = "$tunnelUrl/v1"; key = $keyLine.Substring(8) } | ConvertTo-Json -Compress
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($payload))
# Send credentials over SSH stdin, never in process arguments or console output.
$script = @'
import asyncio
import base64
import datetime
import json
import os
import pathlib

import httpx

from api.db import db_client
from api.services.configuration.local_models import list_local_models
from api.services.configuration.platform_credentials import upsert_platform_credential

payload = json.loads(base64.b64decode('__PAYLOAD__'))


async def main():
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            payload['url'] + '/models',
            headers={'Authorization': 'Bearer ' + payload['key']},
        )
        if response.status_code != 200:
            raise RuntimeError(f'Speaches model check failed: HTTP {response.status_code}')
        if not response.json().get('data'):
            raise RuntimeError('Speaches returned an empty model catalog')

    changes = []
    for kind, provider in (
        ('tts', 'speaches'), ('stt', 'speaches'),
        ('tts', 'ema_lightning'), ('stt', 'mihu_stt'),
    ):
        row = await db_client.get_platform_provider_credential(kind, provider)
        previous = dict(row.credentials or {}) if row else {}
        if (row and row.is_active and previous.get('base_url') == payload['url']
                and previous.get('api_key') == payload['key']):
            continue
        changes.append({
            'service_type': kind, 'provider': provider,
            'credentials': previous if row else None,
            'is_active': row.is_active if row else None,
            'created_by': row.created_by if row else None,
        })

    if changes:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        path = pathlib.Path('/tmp/speaches-credentials-before-' + stamp + '.json')
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as backup:
            json.dump(changes, backup)
        print('Previous configuration saved:', path)
        for old in changes:
            credentials = {
                **(old['credentials'] or {}),
                'base_url': payload['url'], 'api_key': payload['key'],
            }
            await upsert_platform_credential(
                old['service_type'], old['provider'], credentials,
                created_by=old['created_by'], is_active=True,
            )
            print('Updated:', old['service_type'], old['provider'])

    for kind in ('tts', 'stt'):
        result = await list_local_models(kind)
        if result.status != 'ready' or not result.models:
            raise RuntimeError(f'Verasist {kind} model discovery failed: {result.status}')
        print(f'Verasist {kind}: ready ({len(result.models)} models)')
    print('API base URL:', payload['url'])


asyncio.run(main())
'@
$script.Replace('__PAYLOAD__', $encoded) | & ssh -o BatchMode=yes -o ConnectTimeout=10 $Server "docker exec -i $ApiContainer python -"
if ($LASTEXITCODE -ne 0) { throw "Verasist synchronization failed ($LASTEXITCODE)" }
