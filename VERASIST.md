# Verasist speech deployment

## Trendyol, Anka and Freya through the same Verasist connection

Select **Local TTS - Speaches** in Verasist. The model picker discovers:

| Model | Voice | Native sample rate |
| --- | --- | --- |
| `Trendyol/Trendyol-TTS` | `default` | 48000 |
| `krmkayabasi/Anka-TTS` | `male`, `female` | 24000 |
| `freyavoice/Freya-TTS` | `leyla` | 48000 |

All use the existing authenticated `/v1/audio/speech` endpoint through Cloudflare.
PCM streams through the proxy; WAV, FLAC and MP3 are encoded by Speaches. Output
sample rates 8000/16000/24000/48000 and `speed=1` are supported.
When `sample_rate` is omitted, the API returns 24 kHz, including Freya, to match
Verasist's default PCM playback. The model catalog's native rate is descriptive;
it is not the default rate of OpenAI-compatible PCM responses.
Anka's internal
normalization/generation settings retain its package default speech rate (0.85).
Anka and Freya finish synthesis before sending their audio; this integration
does not claim incremental generation for those two models. Voice cloning is
not exposed through this endpoint.

Workers reuse the existing local files in `H:/workspace/tts-test/models`,
the existing Torch/library runtime linked from `.pocket-venv`, and the existing
Freya source at `H:/workspace/tts-test/vendor/FreyaTTS`. Freya's AudioVAE is loaded
from the local Trendyol AudioVAE; Anka uses the local Vocos-24k files, with no
remote model download required. Code/revision receipts already live in the
tts-test checkout and its model catalog manifest.

`.env` enables `TRENDYOL_TTS_URL=http://host.docker.internal:8011`,
`ANKA_TTS_URL=http://host.docker.internal:8013` and
`FREYA_TTS_URL=http://host.docker.internal:8014`.
`scripts/pocket-service.ps1 -Action start -Engine trendyol|anka|freya` controls
each worker (choose one engine value). The main `local-service.ps1` start, sync,
stop and status commands include every configured native worker. After a Windows
reboot, run `scripts/local-service.ps1 start`; Docker alone cannot launch the
native Windows workers.

On this 8 GiB GPU, native Whisper, Pocket, Trendyol, Anka and Freya share a
cross-process GPU lease (`scripts/native_gpu.py`). Each keeps its weights in RAM
between requests, moves them to GPU during inference, then releases GPU memory.
The OS releases the lease if a process exits. GPU operations are serialized;
concurrent calls can wait behind another model. This also adds transfer latency.
The existing Speaches TTS routes reclaim idle CTranslate2 Whisper models before
the larger TTS models run; unrelated active GPU applications still consume VRAM.

Trendyol is slow on this Windows eager backend: the initial local sample produced
2.08 seconds of audio in 21.24 seconds, including the model transfer. This is a
single short sample, not a throughput guarantee. Anka/Freya local samples and
Verasist end-to-end results are recorded in `.native-gpu-runtime/`.

Anka weights are **CC BY-NC 4.0 (non-commercial only)**, as shown in its model card
and the Speaches model attribution. FreyaTTS-small weights/code are Apache-2.0.
Trendyol retains its existing MIT model-card attribution. Existing model package
selections are not changed automatically.

Repeat the GPU coordination and real Verasist speech checks with the training
Python environment:

```powershell
python scripts/test_native_gpu.py
python scripts/test-extra-tts-deployment.py
```

## Local Transformers release: Verasist / Filmler epoch 2

In Verasist select **Local STT - Speaches**, model
`verasist/openai-turbo-tr-verasist-filmler-epoch2`, language `tr`.
The HTTP alias `verasist-filmler-epoch2` resolves to the same model.
The central Verasist credentials are synchronized with `scripts/sync-verasist.ps1`;
existing agent/package selections are preserved.

This backend reads the existing standalone Safetensors release at
`H:/workspace/whisper-train/releases/openai-turbo-tr-verasist-filmler-epoch2/transformers`
directly using Transformers/PyTorch. It does not export, merge, quantize or write
model weights. The existing training Python environment supplies the libraries;
CUDA inference uses FP16 in memory. The original 13 release file SHA-256 values
were checked against `verification.json` after deployment and were unchanged.

`scripts/transformers-stt-service.ps1 start` starts the authenticated native worker
on port 8012. `.env` sets
`WHISPER_TRANSFORMERS_URL=http://host.docker.internal:8012`, which enables the
Speaches model catalog entry and HTTP transcription proxy. The worker uses the
same private API key. `scripts/local-service.ps1 start` starts the worker before
Docker and synchronizes Cloudflare; `sync` also starts/warms this worker. A Docker
restart alone does not start a stopped Windows worker. After a Windows reboot,
run the main `start` command. `stop` and `status` include the native worker.

Rebuild the serving integration with:

```powershell
docker build -f Dockerfile.whisper-serving -t speaches-verasist:cuda .
docker compose -f compose.cuda.yaml -f compose.local.yaml up -d --no-build speaches tunnel
```

The existing `/v1/audio/transcriptions` interface supports Turkish, prompts,
`json`, `text` and `verbose_json`, at most 16 MiB / 120 seconds, with one inference
at a time (429 / Retry-After when busy). Streaming responses, word timestamps,
hotwords and nonzero temperature return 422. Long-form transcripts retain the
complete text; for audio longer than 30 seconds, `verbose_json.segments` is empty
because this release can reset timestamp tokens. This integration targets the
existing Verasist HTTP utterance adapter; WebSocket support for this new model
has not been verified. Existing faster-whisper models keep their current routes.

Verification commands (use `H:/workspace/whisper-train/.venv/Scripts/python.exe`):

```powershell
python scripts/test_transformers_stt.py
python scripts/test-transformers-stt-deployment.py --long-audio
python scripts/test-transformers-stt-deployment.py --base "https://CURRENT-TUNNEL.trycloudflare.com/v1"
python scripts/test-verasist-transformers.py
```

Local, Cloudflare and Verasist reports are saved under
`.transformers-stt-runtime/`. The quick tunnel address changes on tunnel restart;
run `scripts/local-service.ps1 sync` to update Verasist's central endpoint.

## Workstation Cloudflare connection to verasist-server

`scripts/local-service.ps1 start` starts the local speech services and synchronizes
the current Cloudflare URL and API key to the Verasist API container on
`verasist-server`. The SSH alias must work without an interactive password.
After Docker Desktop automatically restarts the containers, run
`scripts/local-service.ps1 sync` to synchronize the new tunnel URL without
restarting the models. `-VerasistServer` overrides the SSH alias.

The sync updates only the central `tts/speaches`, `stt/speaches`,
`tts/ema_lightning`, and `stt/mihu_stt` provider connections. It verifies remote
model discovery, preserves other credential fields, and saves changed credentials
with mode 0600 under `/tmp/speaches-credentials-before-*.json` in the API
container's shared temporary volume. Keys travel through SSH stdin and are not
printed. Existing packages receive the central endpoint when resolved; no API
restart is needed. In the package builder, use **Local TTS — Speaches** or
**Local STT — Speaches** to discover the workstation's current models and voices.

The quick tunnel address changes when the tunnel restarts. Synchronization is
performed by the commands above, not by a background watcher.

This checkout extends upstream revision `7dc79ccfa35e5eeaf5920f8e88119ac3f5e34846`,
matching the deployed Speaches API/dependencies. Existing deployment fixes for
Piper catalog entries and RTC are retained. Dependencies are locked in `uv.lock`;
PyAV 14.2.0 is pinned because 14.4.0 no longer provides Linux Python 3.12 wheels.
The image builds from Ubuntu and this source checkout, without a prebuilt
Speaches application image.

Run from the Verasist repository root:

```sh
export SPEACHES_API_KEY='your-private-service-key'
docker compose -f docker-compose-models.yaml build speaches
docker compose -f docker-compose-models.yaml up -d speaches piper-importer whisper-importer kokoro-importer
```

The existing Speaches model volume retains Piper, Kokoro and Whisper files.
`ENABLE_TURKISH_MODELS=true` loads EMA and mihu into the same Speaches process.
They use the same API key, port, model catalog and audio endpoints as the other
Speaches models. No separate EMA server/container is needed.

- TTS: `canberkkkkkk/ema-lightning`, voice `default`, Turkish. PCM, WAV, FLAC or
  MP3; sample rates 8000, 16000, 24000, 48000; speed 0.25–4; optional seed.
- STT: `mihuai/turkish-stt`, language `tr`. Multipart `file`; JSON, verbose JSON
  or text responses. Maximum file size 16 MiB and decoded duration 120 seconds.
  Verasist submits completed utterances using its existing Speaches STT adapter.
- Admission: `TURKISH__MAX_STREAMS=16`, `TURKISH__STT_MAX_STREAMS=4`,
  `TURKISH__TIMEOUT=120`. Excess requests return 429 with Retry-After. Inference
  streams/buffers are private to each request. Cancellation retains the capacity
  slot until the worker has stopped; slow TTS consumers apply backpressure.
- The models are resident while enabled. Catalog deletion is refused while
  active. Stop the service before removing their cached weights.

In Verasist choose **Local TTS — Speaches** and **Local STT — Speaches** in the
model package builder. STT defaults to automatic language detection (`unknown`)
with the multilingual Whisper base model. Select a language explicitly when
needed; mihu supports Turkish only, so automatic selection resolves to `tr`.
Earlier `ema_lightning` and `mihu_stt` provider IDs remain
compatible and resolve to the same Speaches endpoint through platform credentials.

## Attribution and model terms

**Powered by mihu** applies to `mihuai/turkish-stt`. Its full Community License is
preserved in `NOTICE.mihu`. Combined annual revenue of USD 500,000 or more requires
a separate commercial agreement. The catalog and Verasist provider description
also expose the attribution and license link.

## Focused verification

```sh
uv sync --frozen --extra dev --extra ui
uv run --frozen --extra dev --extra ui pytest tests/turkish -q
```

Production migration order: build; copy the two Turkish model caches into the
existing Speaches volume; verify a temporary candidate; replace Speaches; update
platform credentials for Speaches and legacy provider IDs; verify Verasist;
remove the separate EMA container and deployment files. Keep the previous image
and private credential snapshot until the verification passes.

Turkish STT also includes `duxx/turkish-stt-zipformer`, pinned to
`cebec199e0a9a1bdcd195b9124922b4a33e98bc8`, INT8, modified beam search
with 12 paths. Its CC BY-NC 4.0 license permits non-commercial use only.
It shares the bounded STT pool but uses its own recognizer and private streams.

## Ayaz ASR

Set `ENABLE_TURKISH_MODELS=true` and `ENABLE_AYAZ_STT=true` to expose
`VeliAyaz/ayaz-asr-tr-streaming-0.6b` in the same STT catalog and endpoint.
The INT8 sherpa-onnx 560 ms export is pinned to revision
`a6dbed373347312475dfc3888a163dae9ac67ffb` and runs on CPU. LICENSE and NOTICE
are downloaded with the weights. The existing Whisper GPU backend is unchanged.

Requests use the existing multipart `/v1/audio/transcriptions` interface with
JSON, verbose JSON or text responses. Each request creates a separate stream;
`language=tr` pins Turkish, another supported language pins that language, and
omitting the language enables automatic detection. The current Verasist adapter
submits completed utterances; partial transcripts during live capture are not
exposed by this integration. The shared STT upload, duration, capacity and
cancellation limits also apply to Ayaz.

## Pocket TTS Turkish on this Windows workstation

`wite-tech/pocket-tts-turkish` is served by `scripts/pocket_tts_server.py` in an
isolated Windows environment, reusing the CUDA PyTorch libraries already in
`H:/workspace/tts-test/.venv`. `scripts/setup-pocket.ps1` prepares this environment
without changing that shared runtime. The model is downloaded to
`downloads/pocket-tts-turkish`, pinned to revision
`fcbd37c74dc127be846face0ff36062e9a939f7b`; code packages are pinned in
`scripts/requirements-pocket.txt`. Model attribution is CC BY 4.0, Wite Tech and
Kyutai, as recorded in the original downloaded model card and the API catalog.

`POCKET_TTS_URL=http://host.docker.internal:8010` enables the Speaches proxy and
catalog entry. The private worker uses the same API key as Speaches. Run
`scripts/pocket-service.ps1 -Action start -Device cuda` to start it, or use
`scripts/local-service.ps1 start`, which starts it before Docker. Stop/status
actions also include the worker. All six bundled voices are warmed before ready.

Select Local TTS — Speaches and `wite-tech/pocket-tts-turkish` in Verasist,
then `female_1`, `female_2`, `female_3`, `male_1`, `male_2` or `male_3`.
PCM is streamed immediately; WAV/FLAC/MP3 responses buffer for encoding. The
worker resamples continuously to 8/16/24/48 kHz and supports `speed=1`.
One synthesis runs at a time; concurrent requests return 429 rather than mixing
audio. Disconnects stop synthesis and release admission after the producer exits.

## Trendyol TTS

`TRENDYOL_TTS_URL=http://host.docker.internal:8011` exposes `Trendyol/Trendyol-TTS`
with voice `default`. The native worker reuses the existing standalone merged
weights in `H:/workspace/tts-test/models/Trendyol-TTS` and VoxCPM 2.0.3; no LoRA
merging or second download is necessary. Start/status/stop through
`scripts/pocket-service.ps1 -Engine trendyol -Action start` or the main
`scripts/local-service.ps1` commands. The same private service key is required.

Inference runs in BF16 on CUDA with cfg=2.0, 16 inference steps, denoising off,
and the upstream text normalizer. Native 48 kHz audio is resampled continuously
to the requested output rate. Streaming PCM and buffered WAV/FLAC/MP3 use the
same Speaches endpoint. Speed currently supports 1.0 only.

This model needs about 5.5 GB of GPU memory on this workstation. Its parameters
are parked in RAM and its GPU KV caches released after every generation. The
Speaches Trendyol route unloads idle Whisper models before starting synthesis;
active requests are preserved. This permits sequential GPU STT/TTS in one
pipeline but does not guarantee enough VRAM for concurrent GPU calls. The
worker's one-request admission limit also applies. The tested eager Windows
backend is substantially slower than real time; Pocket remains the lower
latency TTS option. Triton compilation is unavailable in the current runtime.


## Verasist fine-tuned Whisper Turbo (four completed training rounds)

Select **Local STT - Speaches**, model
`yusufblbl/faster-whisper-large-v3-turbo-turkish-verasist`, language `tr`.
The central Verasist connection already points to this workstation's current
Cloudflare endpoint; use the existing private service key. No agent/package
model selection was changed automatically.

This is the FP16 CTranslate2 export of round 4's validation-selected step 2000.
Parent: https://huggingface.co/yusufblbl/whisper-large-v3-turbo-turkish-verasist
Serving export: https://huggingface.co/yusufblbl/faster-whisper-large-v3-turbo-turkish-verasist
Pinned serving revision: `ff68770cafee9c1cea3a3cc661de01e7dc8580a6`.
Parent BF16 validation WER is 7.5895%; full WER was not rerun after CT2 conversion.
The serving weights were checked against the published SHA-256.

Docker is explicitly configured with CUDA, float16 and Whisper TTL -1. Model
weights persist in `speaches_hf-hub-cache`. `model_aliases.json` is mounted read
only; `verasist-turbo-tr` and the parent Transformers model ID resolve to the
serving model. Existing `whisper-1` routing is preserved.

`local-service.ps1 start` and `sync` warm this model before Verasist discovery.
To warm it after an automatic Docker restart, run
`scripts/warm-verasist-whisper.ps1`. The first request after a full restart or
an explicit TTS-driven unload can take longer. Idle models can still be unloaded
by the existing Trendyol coordination to allow GPU TTS.

The OpenAI-compatible multipart endpoint is `/v1/audio/transcriptions`.
WebSocket `/v1/realtime?model=verasist-turbo-tr` was also tested over Cloudflare:
set `session.input_audio_transcription.model` to the serving model ID,
`language` to `tr`, and turn detection to `server_vad` with threshold 0.5,
silence_duration_ms 550 and create_response false. Audio is mono 24 kHz PCM16.
This produces utterance-final text after VAD/commit, not guaranteed word-by-word
partial transcripts. Verasist's existing Speaches adapter submits completed
utterances to the HTTP endpoint.

The serving image `speaches-verasist:cuda` includes the source fixes for HTTP/WS
bearer auth, valid internal transcription URLs, transcription-only turn settings
and manual commits during active speech. The previous runtime image is retained.
For the small serving layer: `docker build -f Dockerfile.whisper-serving -t speaches-verasist:cuda .`.
The normal full Dockerfile also includes these tracked source changes.

Verification:
- CUDA/float16 load and Turkish inference in an isolated container.
- Four-second sample: warm core inference approximately 0.31 seconds; local
  HTTP approximately 0.4-0.6 seconds; Cloudflare approximately 0.86 seconds.
  These are single-sample measurements, excluding VAD/audio capture unless stated.
- Authenticated HTTP, manual WebSocket commit and real-time PCM streaming with
  automatic VAD all returned the sample transcript.
- Missing/wrong keys rejected for both HTTP and WebSocket.
- Verasist API container discovered this exact model and completed remote STT.

Run `scripts/test-verasist-whisper.py --base http://127.0.0.1:8000/v1` using the
local `.venv` to repeat HTTP/WS/VAD checks. To repeat the lightweight regressions:
`Get-Content scripts/check-realtime-serving.py -Raw | docker exec -i speaches python -`.
