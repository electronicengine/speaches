"""Test the three TTS integrations from Verasist using its central credentials."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = '''
import asyncio,io,json,time,wave
import httpx
from api.db import db_client
from api.services.configuration.local_models import list_local_models

async def main():
    catalog=await list_local_models('tts')
    assert catalog.status=='ready'
    models={m.id:m for m in catalog.models}
    jobs=[('Trendyol/Trendyol-TTS','default'),('krmkayabasi/Anka-TTS','male'),
          ('krmkayabasi/Anka-TTS','female'),('freyavoice/Freya-TTS','leyla')]
    tts=await db_client.get_platform_provider_credential('tts','speaches')
    stt=await db_client.get_platform_provider_credential('stt','speaches')
    assert tts and stt and tts.is_active and stt.is_active
    reports=[]
    async with httpx.AsyncClient(timeout=180) as client:
        for model,voice in jobs:
            assert model in models and voice in [v.id for v in models[model].voices]
            cfg=tts.credentials
            start=time.perf_counter()
            r=await client.post(cfg['base_url'].rstrip('/')+'/audio/speech',
                headers={'Authorization':'Bearer '+cfg['api_key']},
                json={'model':model,'voice':voice,'input':'Merhaba, nasılsınız?',
                      'sample_rate':16000,'response_format':'pcm'})
            assert r.status_code==200,f'TTS HTTP {r.status_code}: {model}'
            assert len(r.content)>3200 and len(r.content)%2==0
            seconds=round(time.perf_counter()-start,3)
            buf=io.BytesIO()
            with wave.open(buf,'wb') as wav:
                wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000);wav.writeframes(r.content)
            cfg=stt.credentials
            result=await client.post(cfg['base_url'].rstrip('/')+'/audio/transcriptions',
                headers={'Authorization':'Bearer '+cfg['api_key']},
                data={'model':'verasist/openai-turbo-tr-verasist-filmler-epoch2','language':'tr'},
                files={'file':('tts.wav',buf.getvalue(),'audio/wav')})
            assert result.status_code==200,f'STT HTTP {result.status_code}'
            text=result.json()['text'];assert text.strip()
            reports.append({'model':model,'voice':voice,'tts_status':r.status_code,
                'audio_seconds':len(r.content)/32000,'seconds':seconds,
                'stt_status':result.status_code,'transcript':text})
    print(json.dumps({'base_url':tts.credentials['base_url'],'catalog':'ready','tests':reports},ensure_ascii=True))
asyncio.run(main())
'''

if __name__ == '__main__':
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'verasist-server','docker exec -i verasist-api-1 python -W ignore -'],
        input=SCRIPT.encode('utf-8'), capture_output=True, timeout=600)
    if result.returncode:
        # Do not echo upstream diagnostics which can contain connection credentials.
        raise RuntimeError('Verasist TTS/STT verification failed')
    report = json.loads(result.stdout.decode().strip().splitlines()[-1])
    (ROOT / '.native-gpu-runtime/tts-verasist-verification.json').write_text(
        json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=True))
