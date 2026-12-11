"""Bridge upstream Chatterbox sentence-streamed WAV to Speaches PCM."""
import asyncio
import struct

from fastapi import HTTPException, Response
from fastapi.responses import StreamingResponse
import httpx

from speaches.api_types import Model, ModelTask
from speaches.config import Config

MODEL = 'ResembleAI/chatterbox-multilingual'
VOICES = ['Emily.wav', 'Gianna.wav', 'Robert.wav']
_gate = asyncio.Lock()

def models(config: Config, task: ModelTask | None = None) -> list[Model]:
    if not config.chatterbox_tts_url or task not in (None, 'text-to-speech'):
        return []
    return [Model(id=MODEL, owned_by='ResembleAI', task='text-to-speech', language=['tr'],
        sample_rate=24000, voices=[{'id': v, 'name': v, 'language': 'tr'} for v in VOICES],
        attribution='Resemble AI Chatterbox Multilingual; MIT; PerTh watermark preserved',
        license_url='https://github.com/resemble-ai/chatterbox/blob/master/LICENSE')]

async def speech(config: Config, parameters: dict) -> Response:
    if not config.chatterbox_tts_url:
        raise HTTPException(503, 'Chatterbox is disabled')
    if parameters['voice'] not in VOICES:
        raise HTTPException(422, 'Unknown Chatterbox voice')
    if (parameters.get('sample_rate') or 24000) != 24000:
        raise HTTPException(422, 'Chatterbox currently supports 24000 Hz only')
    if parameters.get('speed', 1) != 1:
        raise HTTPException(422, 'Chatterbox currently supports speed=1 only')
    if _gate.locked():
        raise HTTPException(429, 'Chatterbox is busy')
    await _gate.acquire()
    client = httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5))
    upstream = None
    try:
        payload = {'text': parameters['input'], 'language': 'tr', 'stream': True,
            'voice_mode': 'predefined', 'predefined_voice_id': parameters['voice'],
            'chunk_size': 80, 'seed': parameters.get('seed') or 42,
            'exaggeration': 0.5, 'cfg_weight': 0.5}
        upstream = await client.send(client.build_request('POST',
            config.chatterbox_tts_url.rstrip('/') + '/tts', json=payload), stream=True)
        upstream.raise_for_status()
        iterator = upstream.aiter_bytes()
        prefix = b''
        while len(prefix) < 44:
            prefix += await anext(iterator)
        # The upstream streaming endpoint emits exactly this fixed PCM WAV header.
        if (prefix[:4] != b'RIFF' or prefix[8:16] != b'WAVEfmt '
            or prefix[36:40] != b'data'
            or struct.unpack_from('<IHHI', prefix, 16) != (16, 1, 1, 24000)
            or struct.unpack_from('<H', prefix, 34)[0] != 16):
            raise ValueError('Unexpected Chatterbox WAV header')
    except (httpx.HTTPError, StopAsyncIteration, ValueError):
        if upstream is not None:
            await upstream.aclose()
        await client.aclose()
        _gate.release()
        raise HTTPException(503, 'Chatterbox could not produce audio') from None
    except BaseException:
        if upstream is not None:
            await upstream.aclose()
        await client.aclose()
        _gate.release()
        raise

    async def audio():
        try:
            if prefix[44:]:
                yield prefix[44:]
            async for chunk in iterator:
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()
            _gate.release()

    headers = {'Cache-Control': 'no-store', 'X-Audio-Sample-Rate': '24000'}
    if parameters.get('response_format') == 'pcm':
        return StreamingResponse(audio(), media_type='audio/pcm', headers=headers)
    from speaches.audio import convert_audio_format
    pcm = b''.join([chunk async for chunk in audio()])
    fmt = parameters.get('response_format', 'mp3')
    return Response(convert_audio_format(pcm, 24000, fmt), media_type=f'audio/{fmt}', headers=headers)
