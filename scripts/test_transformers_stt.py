"""HTTP contract tests without loading weights or using CUDA."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import threading
import unittest

import httpx

from transformers_stt_server import MODEL_ID, handler_class


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.started, self.release = threading.Event(), threading.Event()
        self.block = False

        def infer(audio, fields):
            if self.block:
                self.started.set()
                self.release.wait(10)
            if audio == b'bad':
                raise ValueError('private caller detail')
            return {'text': 'Merhaba dünya.', 'language': 'tr', 'duration': 1.0, 'segments': [], 'task': 'transcribe'}

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler_class('contract-test', infer))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.headers = {'Authorization': 'Bearer contract-test'}

    def tearDown(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def post(self, **fields):
        return httpx.post(self.url + '/v1/audio/transcriptions', headers=self.headers,
            data={'model': MODEL_ID, **fields}, files={'file': ('audio.wav', b'audio')})

    def test_auth_and_formats(self):
        self.assertEqual(httpx.get(self.url + '/health').status_code, 401)
        self.assertEqual(httpx.get(self.url + '/health', headers=self.headers).status_code, 200)
        self.assertEqual(self.post().json(), {'text': 'Merhaba dünya.'})
        self.assertEqual(self.post(response_format='text').text, 'Merhaba dünya.')
        self.assertEqual(self.post(response_format='verbose_json').json()['duration'], 1)

    def test_reject_unsupported_options_and_invalid_audio(self):
        for fields in ({'model': 'wrong'}, {'stream': 'true'}, {'language': 'en'},
                {'response_format': 'srt'}, {'temperature': '1'}, {'hotwords': 'test'},
                {'timestamp_granularities[]': 'word'}):
            self.assertEqual(self.post(**fields).status_code, 422)
        bad = httpx.post(self.url + '/v1/audio/transcriptions', headers=self.headers,
            data={'model': MODEL_ID}, files={'file': ('audio.wav', b'bad')})
        self.assertEqual(bad.status_code, 422)
        self.assertNotIn('private caller detail', bad.text)

    def test_admission_remains_held_until_inference_finishes(self):
        self.block = True
        with ThreadPoolExecutor() as pool:
            first = pool.submit(self.post)
            self.assertTrue(self.started.wait(5))
            busy = self.post()
            self.assertEqual(busy.status_code, 429)
            self.assertEqual(busy.headers['retry-after'], '1')
            self.release.set()
            self.assertEqual(first.result().status_code, 200)
        self.assertEqual(self.post().status_code, 200)


if __name__ == '__main__':
    unittest.main()
