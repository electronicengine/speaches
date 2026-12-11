"""Run inside Speaches after copying the local FP16 export to /tmp."""
import hashlib
import json
from pathlib import Path
import shutil
from huggingface_hub.constants import HF_HUB_CACHE

source = Path('/tmp/verasist-corrected-v4')
model_id = 'verasist/faster-whisper-turbo-tr-corrected-v4'
revision = '3069ae73e8ef156e118a53e6e75be1945c7e6f0d'
repo = Path(HF_HUB_CACHE) / ('models--' + model_id.replace('/', '--'))
snapshot = repo / 'snapshots' / revision
snapshot.mkdir(parents=True, exist_ok=True)
for name in ['model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json', 'README.md', 'vocabulary.json']:
    if not (source / name).exists():
        if name == 'vocabulary.json': continue
        raise FileNotFoundError(name)
    shutil.copy2(source / name, snapshot / name)
(repo / 'refs').mkdir(exist_ok=True)
(repo / 'refs/main').write_text(revision)
digest = hashlib.file_digest((snapshot / 'model.bin').open('rb'), 'sha256').hexdigest()
print(json.dumps(dict(model_id=model_id, snapshot=str(snapshot), model_sha256=digest)))
