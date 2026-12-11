"""Repeat local/public inference checks without printing the private service key."""
import argparse
import io
import json
from pathlib import Path
import time

import httpx
import numpy as np
import soundfile as sf

from transformers_stt_server import MODEL_ID

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--sample', type=Path, default=Path('E:/whisper-data/releases/deployment-test.wav'))
    parser.add_argument('--report', type=Path)
    parser.add_argument('--long-audio', action='store_true')
    args = parser.parse_args()
    key = next(line.split('=', 1)[1].strip().strip('\"\'')
        for line in (ROOT / '.env').read_text(encoding='utf-8-sig').splitlines() if line.startswith('API_KEY='))
    headers = {'Authorization': 'Bearer ' + key}
    audio = args.sample.read_bytes()
    tests = []
    with httpx.Client(timeout=180) as client:
        catalog = client.get(args.base + '/models', headers=headers)
        catalog.raise_for_status()
        assert MODEL_ID in [row['id'] for row in catalog.json()['data']]
        for name, fmt in ((MODEL_ID, 'json'), ('verasist-filmler-epoch2', 'verbose_json'), (MODEL_ID, 'text')):
            started = time.perf_counter()
            response = client.post(args.base + '/audio/transcriptions', headers=headers,
                data={'model': name, 'language': 'tr', 'response_format': fmt},
                files={'file': ('sample.wav', audio, 'audio/wav')})
            response.raise_for_status()
            text = response.text if fmt == 'text' else response.json()['text']
            assert text.strip()
            tests.append({'model': name, 'format': fmt, 'status': response.status_code,
                'seconds': round(time.perf_counter() - started, 3), 'text': text})
        for auth in ({}, {'Authorization': 'Bearer invalid-key'}):
            denied = client.post(args.base + '/audio/transcriptions', headers=auth,
                data={'model': MODEL_ID}, files={'file': ('sample.wav', audio, 'audio/wav')})
            assert denied.status_code in (401, 403)
        if args.long_audio:
            wave, rate = sf.read(io.BytesIO(audio), dtype='float32')
            longer = np.tile(wave, int(35 * rate / len(wave)) + 1)[:35 * rate]
            buffer = io.BytesIO()
            sf.write(buffer, longer, rate, format='WAV', subtype='PCM_16')
            started = time.perf_counter()
            response = client.post(args.base + '/audio/transcriptions', headers=headers,
                data={'model': MODEL_ID, 'language': 'tr', 'response_format': 'verbose_json'},
                files={'file': ('long.wav', buffer.getvalue(), 'audio/wav')})
            response.raise_for_status()
            result = response.json()
            # The sample repeats every 4.14 seconds. More than seven decoded repeats
            # demonstrates the native long-form path transcribed past 30 seconds.
            assert result['duration'] == 35 and result['text'].lower().count('araban') >= 8, result
            tests.append({'duration': result['duration'],
                'seconds': round(time.perf_counter() - started, 3), 'text': result['text']})
    report = {'base_url': args.base, 'model': MODEL_ID, 'backend': 'transformers',
        'conversion': False, 'auth_rejected': True, 'tests': tests}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
