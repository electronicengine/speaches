"""Authenticated HTTP and transcription-only realtime smoke tests."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import time

import numpy as np
import requests
import soundfile as sf
import websockets

MODEL = 'yusufblbl/faster-whisper-large-v3-turbo-turkish-verasist'
ROOT = Path(__file__).resolve().parents[1]


async def realtime(base, key, sample, automatic=False):
    wave, rate = sf.read(sample, dtype='float32')
    assert rate == 16000
    pcm = (np.clip(np.interp(np.arange(round(len(wave)*1.5))/1.5, np.arange(len(wave)), wave), -1, 32767/32768)*32768).astype('<i2').tobytes()
    url = base.replace('http://','ws://').replace('https://','wss://') + '/realtime?model=' + MODEL
    async with websockets.connect(url, additional_headers={'Authorization':'Bearer '+key}, open_timeout=30) as ws:
        assert json.loads(await asyncio.wait_for(ws.recv(),30))['type']=='session.created'
        await ws.send(json.dumps(dict(type='session.update',session=dict(input_audio_transcription=dict(model=MODEL,language='tr'),turn_detection=dict(type="server_vad",threshold=0.5,silence_duration_ms=550,create_response=False)))))
        while True:
            event=json.loads(await asyncio.wait_for(ws.recv(),30))
            if event['type']=='error':raise RuntimeError(event)
            if event['type']=='session.updated':
                assert event['session']['turn_detection']['create_response'] is False
                break
        started=time.perf_counter()
        async def receive_result():
            while True:
                event=json.loads(await asyncio.wait_for(ws.recv(),60))
                if event['type']=='error':raise RuntimeError(event)
                if event['type']=='conversation.item.input_audio_transcription.completed':
                    assert event['transcript'].strip()
                    return dict(transcript=event['transcript'],seconds=round(time.perf_counter()-started,3),mode='real-time PCM streaming with automatic VAD' if automatic else 'manual utterance commit over WebSocket')
        receiving=asyncio.create_task(receive_result())
        if automatic:
            stream=pcm+bytes(24000*2*2)
            for offset in range(0,len(stream),9600):
                if receiving.done():break
                await ws.send(json.dumps(dict(type='input_audio_buffer.append',audio=base64.b64encode(stream[offset:offset+9600]).decode())))
                await asyncio.sleep(0.2)
        else:
            await ws.send(json.dumps(dict(type='input_audio_buffer.append',audio=base64.b64encode(pcm).decode())))
            await ws.send(json.dumps(dict(type='input_audio_buffer.commit')))
        return await receiving


def main():
    global MODEL
    p=argparse.ArgumentParser();p.add_argument('--base',default='http://127.0.0.1:18000/v1');p.add_argument('--report');p.add_argument('--model',default=MODEL);args=p.parse_args()
    MODEL=args.model
    key=next(x.split('=',1)[1] for x in (ROOT/'.env').read_text().splitlines() if x.startswith('API_KEY='))
    headers={'Authorization':'Bearer '+key};sample=Path(r'E:\whisper-data\releases\deployment-test.wav')
    for attempt in range(30):
        try:
            health=requests.get(args.base.removesuffix('/v1')+'/health',headers=headers,timeout=2)
            if health.status_code==200:break
        except requests.RequestException:pass
        time.sleep(1)
    assert requests.get(args.base+'/models',timeout=30).status_code in (401,403)
    response=requests.get(args.base+'/models',headers=headers,timeout=30);response.raise_for_status();assert MODEL in [x['id'] for x in response.json()['data']]
    results=[]
    for i in range(2):
        started=time.perf_counter()
        with sample.open('rb') as audio:
            response=requests.post(args.base+'/audio/transcriptions',headers=headers,files={'file':('test.wav',audio,'audio/wav')},data=dict(model=MODEL,language='tr',response_format='json'),timeout=60)
        response.raise_for_status();result=response.json();assert result['text'].strip();results.append(dict(seconds=round(time.perf_counter()-started,3),text=result['text']))
    report=dict(model=MODEL,base_url=args.base,http=results,realtime=asyncio.run(realtime(args.base,key,sample)),realtime_vad=asyncio.run(realtime(args.base,key,sample,automatic=True)))
    if args.report:Path(args.report).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
