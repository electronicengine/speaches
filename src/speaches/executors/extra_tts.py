from speaches.api_types import Model, ModelTask
from speaches.config import Config

SPECS = {
    'krmkayabasi/Anka-TTS': ('anka_tts_url', ['male', 'female'], 24000,
        'Anka TTS by KrmKayabasi; CC BY-NC 4.0 (non-commercial only)',
        'https://huggingface.co/krmkayabasi/Anka-TTS#license'),
    'freyavoice/Freya-TTS': ('freya_tts_url', ['leyla'], 48000,
        'FreyaTTS-small by Freya Voice; Apache-2.0',
        'https://github.com/freyavoiceai/FreyaTTS/blob/main/LICENSE'),
}


def models(config: Config, task: ModelTask | None = None) -> list[Model]:
    if task not in (None, 'text-to-speech'):
        return []
    return [Model(id=model_id, owned_by=model_id.split('/')[0], task='text-to-speech',
        language=['tr'], sample_rate=spec[2],
        voices=[{'id': voice, 'name': voice, 'language': 'tr'} for voice in spec[1]],
        attribution=spec[3], license_url=spec[4])
        for model_id, spec in SPECS.items() if getattr(config, spec[0])]
