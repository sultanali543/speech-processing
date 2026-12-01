from io import BytesIO
import numpy as np
import soundfile as sf
import pytest
from fastapi.testclient import TestClient
from backend import main
from backend.audio import read_audio


def mp3(seconds=1, channels=1, bitrate='CONSTANT'):
    rate = 16000
    samples = np.sin(np.arange(int(rate*seconds)) * (2*np.pi*300/rate))*.2
    samples = np.tile(samples[:,None], (1,channels))
    out = BytesIO()
    sf.write(out, samples, rate, format='MP3', bitrate_mode=bitrate)
    return out.getvalue()


@pytest.mark.parametrize('channels,bitrate', [(1,'CONSTANT'), (2,'VARIABLE')])
def test_mp3_clean_and_transcribe(channels, bitrate, monkeypatch):
    payload = mp3(channels=channels, bitrate=bitrate)
    samples, rate = read_audio(payload)
    assert samples.shape == (16000,channels)
    assert rate == 16000
    client = TestClient(main.app)
    response = client.post('/api/clean', files={'file':('recording.mp3',payload,'audio/mpeg')}, data={'method':'spectral'})
    assert response.status_code == 200
    assert response.headers['content-type'] == 'audio/wav'
    assert read_audio(response.content)[0].shape == samples.shape
    def transcribe(audio, language):
        assert len(audio) == 16000 and np.max(np.abs(audio)) > .1
        return {'text':'decoded MP3', 'segments':[], 'status':'ok'}
    monkeypatch.setattr(main.transcriber,'transcribe',transcribe)
    response = client.post('/api/transcribe',files={'file':('recording.mp3',payload,'audio/mpeg')})
    assert response.status_code == 200
    assert response.json()['text'] == 'decoded MP3'


def test_corrupt_mp3_returns_400():
    response = TestClient(main.app).post('/api/clean',files={'file':('broken.mp3',b'not an mp3','audio/mpeg')})
    assert response.status_code == 400


def test_long_compressed_mp3_rejected():
    with pytest.raises(ValueError,match='3 minutes'):
        read_audio(mp3(seconds=181))
