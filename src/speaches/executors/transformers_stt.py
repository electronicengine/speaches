"""Route the unchanged local epoch-2 release to its native Transformers worker."""
import os

from fastapi import HTTPException, Response, UploadFile
import httpx

from speaches.api_types import Model, ModelTask
from speaches.config import Config

MODEL = 'verasist/openai-turbo-tr-verasist-filmler-epoch2'


def models(task: ModelTask | None = None) -> list[Model]:
    if not os.environ.get('WHISPER_TRANSFORMERS_URL') or task not in (None, 'automatic-speech-recognition'):
        return []
    return [Model(id=MODEL, owned_by='verasist', task='automatic-speech-recognition', language=['tr'])]


async def transcription(config: Config, file: UploadFile, parameters: dict) -> Response:
    url = os.environ.get('WHISPER_TRANSFORMERS_URL')
    if not url:
        raise HTTPException(503, 'Transformers STT is disabled')
    if file.size is not None and file.size > 16 * 1024 * 1024:
        raise HTTPException(413, 'Audio exceeds 16 MiB')
    audio = await file.read(16 * 1024 * 1024 + 1)
    if len(audio) > 16 * 1024 * 1024:
        raise HTTPException(413, 'Audio exceeds 16 MiB')
    headers = {'Authorization': f'Bearer {config.api_key.get_secret_value()}'} if config.api_key else {}
    data = {k: str(v).lower() if isinstance(v, bool) else str(v)
        for k, v in parameters.items() if v is not None}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=5)) as client:
            result = await client.post(url.rstrip('/') + '/v1/audio/transcriptions',
                headers=headers, data=data,
                files={'file': (file.filename or 'audio.wav', audio, file.content_type or 'application/octet-stream')})
    except httpx.TimeoutException:
        raise HTTPException(504, 'Transformers transcription timed out') from None
    except httpx.HTTPError:
        raise HTTPException(503, 'Transformers worker is unavailable') from None
    if result.status_code != 200:
        status = result.status_code if result.status_code in (413, 422, 429) else 503
        raise HTTPException(status, 'Transformers worker rejected the request',
            headers={'Retry-After': '1'} if status == 429 else None)
    return Response(result.content, media_type=result.headers.get('content-type', 'application/json'),
        headers={'Cache-Control': 'no-store'})
