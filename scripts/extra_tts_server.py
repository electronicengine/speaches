"""Local Anka and Freya backends sharing the authenticated speech worker contract."""
import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch
import uvicorn

from native_gpu import gpu_lease
from pocket_tts_server import create_app

MODELS = Path('H:/workspace/tts-test/models')


def local_vae(device):
    from voxcpm.modules.audiovae import AudioVAEV2, AudioVAEConfigV2

    vae = AudioVAEV2(AudioVAEConfigV2())
    state = torch.load(MODELS / 'Trendyol-TTS/audiovae.pth', map_location='cpu', weights_only=True)
    vae.load_state_dict(state.get('state_dict', state), strict=True)
    return vae.to(device).float().eval().requires_grad_(False)


class AnkaEngine:
    sample_rate = 24000

    def __init__(self, device):
        import f5_tts.api as api
        from anka import AnkaTTS

        original = api.load_vocoder
        api.load_vocoder = lambda name, *args, **kwargs: original(
            name, True, str(MODELS / 'Vocos-24k'), device='cpu')
        try:
            self.model = AnkaTTS.from_pretrained(str(MODELS / 'Anka-TTS'), device='cpu', progress=False)
        finally:
            api.load_vocoder = original
        self.device = device

    def stream(self, text, voice='male', seed=None):
        engine = self.model._engine
        with gpu_lease():
            try:
                engine.ema_model.to(self.device)
                engine.vocoder.to(self.device)
                engine.device = self.device
                self.model.device = self.device
                with torch.inference_mode():
                    audio = self.model.synthesize(text, voice=voice, seed=42 if seed is None else seed,
                        nfe_step=32, cfg_strength=2.0, speed=0.85, normalize=True, progress=False)
                yield np.asarray(audio, dtype=np.float32).flatten()
            finally:
                engine.ema_model.to('cpu')
                engine.vocoder.to('cpu')
                engine.device = self.model.device = 'cpu'
                gc.collect()
                torch.cuda.empty_cache()


class FreyaEngine:
    sample_rate = 48000

    def __init__(self, device):
        sys.path.insert(0, 'H:/workspace/tts-test/vendor/FreyaTTS')
        import freyatts.pipeline as pipeline

        pipeline.load_audio_vae = local_vae
        self.model = pipeline.FreyaTTS.from_pretrained(str(MODELS / 'Freya-TTS'), device='cpu')
        self.device = device

    def stream(self, text, voice='leyla', seed=None):
        with gpu_lease():
            try:
                self.model.model.to(self.device)
                self.model.vae.to(self.device)
                self.model.device = self.device
                with torch.inference_mode():
                    audio = self.model.synthesize(text, steps=32, seed=9 if seed is None else seed)
                yield np.asarray(audio, dtype=np.float32).flatten()
            finally:
                self.model.model.to('cpu')
                self.model.vae.to('cpu')
                self.model.device = 'cpu'
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', required=True, choices=['anka', 'freya'])
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()
    if args.engine == 'anka':
        app = create_app(args.device, model_id='krmkayabasi/Anka-TTS',
            voices=('male', 'female'), loader=AnkaEngine, worker_name='Anka TTS')
        port = 8013
    else:
        app = create_app(args.device, model_id='freyavoice/Freya-TTS',
            voices=('leyla',), loader=FreyaEngine, worker_name='Freya TTS')
        port = 8014
    uvicorn.run(app, host='0.0.0.0', port=port)
