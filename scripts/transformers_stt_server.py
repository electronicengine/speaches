"""Serve the unchanged local Whisper release using the training Python runtime.

No weight export, merge, download or CTranslate2 conversion is performed.
"""
import argparse
from email.parser import BytesParser
from email.policy import default
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
from pathlib import Path
import threading
from native_gpu import gpu_lease

MODEL_ID = 'verasist/openai-turbo-tr-verasist-filmler-epoch2'
RELEASE = Path('H:/workspace/whisper-train/releases/openai-turbo-tr-verasist-filmler-epoch2/transformers')
MAX_UPLOAD = 16 * 1024 * 1024
MAX_SECONDS = 120
log = logging.getLogger('transformers-stt')


class InvalidAudio(ValueError):
    pass


def parse_upload(content_type, body):
    if not content_type.lower().startswith('multipart/form-data;'):
        raise ValueError('Expected multipart/form-data')
    message = BytesParser(policy=default).parsebytes(
        ('Content-Type: ' + content_type + '\r\nMIME-Version: 1.0\r\n\r\n').encode() + body)
    fields, audio = {}, None
    if not message.is_multipart():
        raise ValueError('Invalid multipart upload')
    for part in message.iter_parts():
        name = part.get_param('name', header='content-disposition')
        value = part.get_payload(decode=True)
        if name == 'file':
            if audio is not None:
                raise ValueError('Send exactly one audio file')
            audio = value
        elif name:
            fields[name] = value.decode('utf-8')
    if not audio:
        raise ValueError('Audio file is required')
    if len(audio) > MAX_UPLOAD:
        raise ValueError('Audio exceeds 16 MiB')
    return fields, audio


def validate(fields):
    if fields.get('model') != MODEL_ID:
        raise ValueError('Unknown model')
    if fields.get('stream', 'false').lower() not in ('false', '0'):
        raise ValueError('Streaming responses are not supported')
    if fields.get('response_format', 'json') not in ('json', 'text', 'verbose_json'):
        raise ValueError('Use json, text or verbose_json')
    if fields.get('language', 'tr') not in ('tr', 'turkish', 'unknown', 'auto', ''):
        raise ValueError('This release is served in Turkish only')
    if float(fields.get('temperature', '0')) != 0:
        raise ValueError('Only temperature=0 is supported')
    if fields.get('hotwords'):
        raise ValueError('Hotwords are not supported')
    if fields.get('timestamp_granularities[]', 'segment') != 'segment':
        raise ValueError('Only segment timestamps are supported')


class Transcriber:
    def __init__(self, release, device):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        if not (release / 'model.safetensors.index.json').is_file():
            raise FileNotFoundError('Standalone release weights are missing')
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        dtype = torch.float16 if device == 'cuda' else torch.float32
        self.device = device
        self.processor = AutoProcessor.from_pretrained(str(release), local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(release), local_files_only=True, torch_dtype=dtype,
            attn_implementation='sdpa').eval()
        self.model = model
        self.pipe = pipeline('automatic-speech-recognition', model=model,
            tokenizer=self.processor.tokenizer, feature_extractor=self.processor.feature_extractor,
            device='cpu', torch_dtype=dtype)
        self.pipe.device = torch.device(device)

    def __call__(self, audio, fields):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        import torch

        try:
            with sf.SoundFile(io.BytesIO(audio)) as source:
                rate = source.samplerate
                duration = len(source) / rate
                if not 0 < duration <= MAX_SECONDS or source.channels > 8:
                    raise InvalidAudio('Audio must be between 0 and 120 seconds, at most 8 channels')
                wave = source.read(dtype='float32', always_2d=True).mean(axis=1)
            if not np.isfinite(wave).all():
                raise InvalidAudio('Audio contains invalid samples')
        except InvalidAudio:
            raise
        except Exception:
            raise InvalidAudio('Audio could not be decoded; use WAV, FLAC, OGG or MP3') from None
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            wave = resample_poly(wave, 16000 // divisor, rate // divisor).astype('float32')
        kwargs = {'language': 'tr', 'task': 'transcribe', 'do_sample': False}
        with gpu_lease():
            try:
                self.model.to(self.device)
                if fields.get('prompt'):
                    kwargs['prompt_ids'] = self.processor.get_prompt_ids(
                        fields['prompt'], return_tensors='pt').to(self.device)
                with torch.inference_mode():
                    result = self.pipe({'raw': wave, 'sampling_rate': 16000},
                        generate_kwargs=kwargs, return_timestamps=True)
            finally:
                self.model.to('cpu')
                kwargs.pop('prompt_ids', None)
                torch.cuda.empty_cache()
        text = result['text'].strip()
        segments = []
        for index, chunk in enumerate(result.get('chunks', [])):
            start, end = chunk['timestamp']
            segments.append({'id': index, 'start': start or 0.0,
                'end': duration if end is None else end, 'text': chunk['text']})
        # This fine-tuned release can reset timestamp tokens in long-form generation.
        # Preserve the complete transcript without publishing misleading segment offsets.
        if duration > 30:
            segments = []
        return {'text': text, 'language': 'tr', 'task': 'transcribe',
            'duration': duration, 'segments': segments}


def handler_class(key, transcribe):
    admission = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def log_message(self, *args):
            pass  # Do not log caller text, audio or credentials.

        def reply(self, status, value, text=False):
            body = value.encode('utf-8') if text else json.dumps(value, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'text/plain; charset=utf-8' if text else 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            if status == 429:
                self.send_header('Retry-After', '1')
            self.close_connection = True
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                pass

        def authorized(self):
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + key):
                self.reply(401, {'detail': 'Invalid API key'})
                return False
            return True

        def do_GET(self):
            if not self.authorized():
                return
            if self.path == '/health':
                self.reply(200, {'status': 'ready', 'model': MODEL_ID,
                    'backend': 'transformers', 'device': getattr(transcribe, 'device', 'test')})
            else:
                self.reply(404, {'detail': 'Not found'})

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != '/v1/audio/transcriptions':
                self.reply(404, {'detail': 'Not found'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_UPLOAD + 65536:
                self.reply(413, {'detail': 'Upload limit is 16 MiB'})
                return
            try:
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError('Incomplete upload')
                fields, audio = parse_upload(self.headers.get('Content-Type', ''), body)
                validate(fields)
            except (ValueError, UnicodeError):
                self.reply(422, {'detail': 'Invalid audio or transcription parameters'})
                return
            if not admission.acquire(blocking=False):
                self.reply(429, {'detail': 'Transcription is busy'})
                return
            try:
                result = transcribe(audio, fields)
                fmt = fields.get('response_format', 'json')
                self.reply(200, result['text'] if fmt == 'text' else
                    result if fmt == 'verbose_json' else {'text': result['text']}, text=fmt == 'text')
            except (ValueError, UnicodeError):
                self.reply(422, {'detail': 'Invalid audio or transcription parameters'})
            except Exception:
                log.error('Transcription failed; caller data omitted')
                self.reply(500, {'detail': 'Transcription failed'})
            finally:
                # Retain admission until inference has actually finished, even on disconnect.
                admission.release()

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', type=Path, default=RELEASE)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--port', type=int, default=8012)
    args = parser.parse_args()
    env = Path(__file__).resolve().parents[1] / '.env'
    key = next((line.split('=', 1)[1].strip().strip('\"\'')
        for line in env.read_text(encoding='utf-8-sig').splitlines() if line.startswith('API_KEY=')), '')
    if not key:
        raise RuntimeError('API_KEY is required')
    transcriber = Transcriber(args.release.resolve(), args.device)
    server = ThreadingHTTPServer(('0.0.0.0', args.port), handler_class(key, transcriber))
    print(json.dumps({'state': 'ready', 'model': MODEL_ID, 'release': str(args.release),
        'port': args.port, 'device': args.device}), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
