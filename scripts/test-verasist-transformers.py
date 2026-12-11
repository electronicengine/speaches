"""Verify discovery, central credential resolution and real STT from Verasist."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', default='verasist-server')
    parser.add_argument('--sample', type=Path, default=Path('E:/whisper-data/releases/deployment-test.wav'))
    args = parser.parse_args()
    audio = base64.b64encode(args.sample.read_bytes()).decode('ascii')
    script = '''
import asyncio, base64, json, time
import httpx
from api.services.configuration.local_models import list_local_models
from api.services.configuration.platform_credentials import apply_platform_credentials
from api.services.configuration.registry import SpeachesSTTConfiguration
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration

MODEL='verasist/openai-turbo-tr-verasist-filmler-epoch2'
async def main():
    catalog=await list_local_models('stt')
    assert catalog.status=='ready' and MODEL in [m.id for m in catalog.models]
    cfg=EffectiveAIModelConfiguration(stt=SpeachesSTTConfiguration(model=MODEL,language='tr'))
    cfg=await apply_platform_credentials(cfg,sections=['stt'])
    key=cfg.stt.api_key
    if hasattr(key,'get_secret_value'):key=key.get_secret_value()
    assert key and cfg.stt.base_url.startswith('https://')
    started=time.perf_counter()
    async with httpx.AsyncClient(timeout=180) as client:
        response=await client.post(cfg.stt.base_url.rstrip('/')+'/audio/transcriptions',
            headers={'Authorization':'Bearer '+key},
            data={'model':cfg.stt.model,'language':cfg.stt.language},
            files={'file':('sample.wav',base64.b64decode('__AUDIO__'),'audio/wav')})
        assert response.status_code==200, f'STT HTTP {response.status_code}'
        text=response.json()['text']
        assert text.strip()
    print(json.dumps({'model':MODEL,'catalog':'ready','credentials':'resolved',
        'base_url':cfg.stt.base_url,'status':response.status_code,
        'seconds':round(time.perf_counter()-started,3),'text':text},ensure_ascii=True))
asyncio.run(main())
'''.replace('__AUDIO__', audio)
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        args.server, 'docker exec -i verasist-api-1 python -W ignore -'],
        input=script, text=True, capture_output=True, timeout=240)
    if result.returncode:
        raise RuntimeError('Verasist inference verification failed; credentials and upstream diagnostics withheld')
    report = json.loads(result.stdout.strip().splitlines()[-1])
    (ROOT / '.transformers-stt-runtime/verasist-verification.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
