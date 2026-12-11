"""Regression: omitted PCM sample_rate must match Verasist's 24 kHz playback."""
import io
import json
from pathlib import Path
import time

import httpx
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


if __name__ == '__main__':
    key = next(line.split('=', 1)[1] for line in (ROOT / '.env').read_text().splitlines()
        if line.startswith('API_KEY='))
    headers = {'Authorization': 'Bearer ' + key}
    base = 'http://127.0.0.1:8000/v1/audio/speech'
    body = {'model': 'freyavoice/Freya-TTS', 'voice': 'leyla', 'input': 'Merhaba, nasılsınız?',
        'response_format': 'pcm', 'seed': 9}
    with httpx.Client(timeout=180) as client:
        deadline = time.monotonic() + 180
        while True:
            try:
                ready = client.get('http://127.0.0.1:8000/health', headers=headers, timeout=3)
                if ready.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError('Speaches startup did not finish')
            time.sleep(1)
        default = client.post(base, headers=headers, json=body)
        default.raise_for_status()
        assert default.headers['x-audio-sample-rate'] == '24000'
        explicit = client.post(base, headers=headers, json={**body, 'sample_rate': 48000})
        explicit.raise_for_status()
        assert explicit.headers['x-audio-sample-rate'] == '48000'
        low = np.frombuffer(default.content, dtype='<i2').astype('float32')
        high = np.frombuffer(explicit.content, dtype='<i2').astype('float32')
        assert abs(len(low) / 24000 - len(high) / 48000) < 0.03
        reduced = resample_poly(high, 1, 2)
        size = min(len(reduced), len(low))
        correlation = float(np.corrcoef(low[20:size-20], reduced[20:size-20])[0, 1])
        assert correlation > .98, correlation
        wav = client.post(base, headers=headers, json={**body, 'response_format': 'wav'})
        wav.raise_for_status()
        decoded, rate = sf.read(io.BytesIO(wav.content))
        assert rate == 24000 and abs(len(decoded) / rate - len(low) / 24000) < .03
    report = {'model': body['model'], 'default_pcm_rate': 24000, 'explicit_pcm_rate': 48000,
        'default_seconds': len(low) / 24000, 'explicit_seconds': len(high) / 48000,
        'resampled_waveform_correlation': correlation, 'default_wav_rate': rate}
    (ROOT / '.native-gpu-runtime/freya-sample-rate-verification.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
