from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from backend import enhancement, main
from backend.audio import wav_bytes, read_wav


def test_neural_route_and_resampling_preserve_duration_and_channels(monkeypatch):
    class FakeDenoiser:
        def __call__(self, samples, rate):
            return SimpleNamespace(samples=np.zeros(len(samples) * 16000 // rate), sample_rate=16000)
    monkeypatch.setattr(enhancement, '_denoiser', FakeDenoiser())
    samples = np.full((4800, 2), .2, dtype=np.float32)
    response = TestClient(main.app).post('/api/clean', files={'file': ('sample.wav', wav_bytes(samples,48000))}, data={'strength': '.85'})
    assert response.status_code == 200
    audio, rate = read_wav(response.content)
    assert audio.shape == samples.shape
    assert rate == 48000
    np.testing.assert_allclose(audio, .03, atol=.0001)


def test_silent_and_bypass_do_not_require_model():
    samples = np.zeros((1600, 2), dtype=np.float32)
    np.testing.assert_array_equal(enhancement.enhance_audio(samples, 16000), samples)
    samples[:] = .1
    np.testing.assert_array_equal(enhancement.enhance_audio(samples, 16000, 0), samples)


def test_missing_model_returns_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setattr(enhancement, '_denoiser', None)
    monkeypatch.setattr(enhancement, 'MODEL', tmp_path / 'missing.onnx')
    response = TestClient(main.app).post('/api/clean', files={'file': ('sample.wav', wav_bytes(np.ones(1600)*.1, 16000))})
    assert response.status_code == 503
