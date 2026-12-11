"""Small dependency/transport regression checks; no model inference or secrets."""
from types import SimpleNamespace

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
import numpy as np
from starlette.websockets import WebSocketDisconnect

from speaches.config import Config
from speaches.dependencies import ApiKeyDependency, get_config
from speaches.realtime.input_audio_buffer import InputAudioBuffer
from speaches.realtime.session import create_session_object_configuration
from speaches.realtime.session_event_router import handle_session_update_event
from speaches.types.realtime import SessionUpdateEvent

app = FastAPI(dependencies=[ApiKeyDependency])
app.dependency_overrides[get_config] = lambda: Config(api_key='test-only')


@app.get('/probe')
def probe():
    return {'ok': True}


@app.websocket('/probe')
async def probe_ws(ws: WebSocket):
    await ws.accept()
    await ws.send_json({'ok': True})
    await ws.close()


with TestClient(app) as client:
    for headers in ({}, {'Authorization': 'Bearer wrong'}):
        assert client.get('/probe', headers=headers).status_code == 403
        try:
            with client.websocket_connect('/probe', headers=headers):
                raise AssertionError('Unauthenticated websocket accepted')
        except WebSocketDisconnect as error:
            assert error.code == 1008
    headers = {'Authorization': 'Bearer test-only'}
    assert client.get('/probe', headers=headers).status_code == 200
    with client.websocket_connect('/probe', headers=headers) as ws:
        assert ws.receive_json()['ok']

events = []
pubsub = SimpleNamespace(publish_nowait=events.append)
ctx = SimpleNamespace(session=create_session_object_configuration('test'), pubsub=pubsub)
event = SessionUpdateEvent.model_validate({
    'type': 'session.update', 'session': {
        'turn_detection': {'create_response': False, 'silence_duration_ms': 550, 'threshold': 0.5},
        'input_audio_transcription': {'model': 'test', 'language': 'tr'},
    },
})
handle_session_update_event(ctx, event)
assert ctx.session.turn_detection.create_response is False
assert ctx.session.turn_detection.threshold == 0.5
assert all(e.type != 'error' for e in events)

buffer = InputAudioBuffer(pubsub)
buffer.append(np.arange(1600, dtype=np.float32))
buffer.vad_state.audio_start_ms = 20
assert np.array_equal(buffer.data_w_vad_applied, buffer.data[320:])
buffer.vad_state.audio_end_ms = 50
assert np.array_equal(buffer.data_w_vad_applied, buffer.data[320:800])
print('PASS: HTTP/WS auth, transcription-only settings, manual commit boundaries')
