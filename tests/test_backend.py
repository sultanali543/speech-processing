from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend import main
from backend.audio import clean_audio, read_wav, recognition_audio, wav_bytes
from backend.transcription import UNCLEAR, Transcriber, result_from_segments, review_segment

client = TestClient(main.app)


def recording(seconds=1, channels=1):
    rate = 16000
    t = np.arange(int(rate * seconds)) / rate
    samples = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    return wav_bytes(np.tile(samples[:, None], (1, channels)), rate)


def candidate(**overrides):
    values = dict(start=0, end=1, text='Hello world', no_speech_prob=0.01,
                  avg_logprob=-0.2, compression_ratio=1.1,
                  words=[SimpleNamespace(probability=0.9)])
    values.update(overrides)
    return SimpleNamespace(**values)


def test_noise_gate_reduces_stationary_noise_and_preserves_length():
    rng = np.random.default_rng(10)
    rate = 16000
    audio = rng.normal(0, 0.025, (rate * 3, 1)).astype(np.float32)
    t = np.arange(rate) / rate
    audio[rate:2*rate, 0] += 0.3 * np.sin(2 * np.pi * 440 * t)
    cleaned = clean_audio(audio, rate)
    assert cleaned.shape == audio.shape
    assert np.isfinite(cleaned).all()
    assert np.mean(cleaned[:rate // 2] ** 2) < np.mean(audio[:rate // 2] ** 2)
    assert np.sqrt(np.mean(cleaned[rate:2*rate] ** 2)) > 0.15


def test_stereo_cleaning_round_trip():
    response = client.post('/api/clean', files={'file': ('voice.wav', recording(channels=2))}, data={'method': 'spectral'})
    assert response.status_code == 200
    audio, rate = read_wav(response.content)
    assert audio.shape == (16000, 2)
    assert rate == 16000
    assert 'cleaned.wav' in response.headers['content-disposition']


def test_zero_strength_and_silence_preserved():
    audio, rate = read_wav(recording())
    np.testing.assert_array_equal(clean_audio(audio, rate, 0), audio)
    silence = np.zeros((16000, 1), dtype=np.float32)
    np.testing.assert_array_equal(clean_audio(silence, rate), silence)


@pytest.mark.parametrize('data', [b'', b'not audio', b'RIFF\x00\x00\x00\x00WAVE'])
def test_invalid_files_return_clear_errors(data):
    response = client.post('/api/clean', files={'file': ('bad.wav', data)})
    assert response.status_code == 400


def test_reject_non_wav_even_with_wav_filename():
    output = BytesIO()
    sf.write(output, np.zeros(16000), 16000, format='FLAC')
    response = client.post('/api/clean', files={'file': ('fake.wav', output.getvalue())})
    assert response.status_code == 400


def test_invalid_strength_and_language():
    assert client.post('/api/clean', files={'file': ('voice.wav', recording())},
                       data={'strength': '1.2'}).status_code == 422
    assert client.post('/api/transcribe', files={'file': ('voice.wav', recording())},
                       data={'language': 'invalid'}).status_code == 422


def test_duration_and_float_validation():
    with pytest.raises(ValueError, match='3 minutes'):
        read_wav(wav_bytes(np.zeros(16000 * 181, dtype=np.float32), 16000))
    output = BytesIO()
    sf.write(output, np.full(16000, np.nan), 16000, format='WAV', subtype='FLOAT')
    with pytest.raises(ValueError, match='invalid'):
        read_wav(output.getvalue())


def test_antiphase_stereo_does_not_cancel_speech():
    samples, rate = read_wav(recording())
    stereo = np.column_stack((samples[:, 0], -samples[:, 0]))
    assert np.max(np.abs(recognition_audio(stereo, rate))) > 0.2
    assert len(recognition_audio(np.zeros((44100, 1)), 44100)) == 16000


@pytest.mark.parametrize('changes', [dict(no_speech_prob=0.8), dict(avg_logprob=-1.2),
    dict(compression_ratio=3), dict(words=[]), dict(words=[SimpleNamespace(probability=0.1)])])
def test_uncertain_output_is_suppressed(changes):
    result = review_segment(candidate(**changes))
    assert result['status'] == 'unclear'
    assert result['text'] == UNCLEAR
    assert 'Hello world' not in str(result)


def test_partial_transcript_and_download_have_no_rejected_words(monkeypatch):
    items = [review_segment(candidate()), review_segment(candidate(start=2, end=3,
             text='Invented secret text', avg_logprob=-2))]
    def fake_transcribe(audio, language):
        assert audio.ndim == 1
        return result_from_segments(items, language, len(audio) / 16000)
    monkeypatch.setattr(main.transcriber, 'transcribe', fake_transcribe)
    response = client.post('/api/transcribe', files={'file': ('voice.wav', recording())},
                           data={'source': 'cleaned', 'method': 'spectral'})
    assert response.json()['status'] == 'partial'
    assert 'Invented secret text' not in response.text
    download = client.post('/api/transcribe', files={'file': ('voice.wav', recording())},
                           data={'output': 'txt'})
    assert UNCLEAR in download.text
    assert 'Invented secret text' not in download.text
    assert 'Hello world' in download.text


def test_no_speech_needs_no_model():
    assert Transcriber().transcribe(np.zeros(16000))['status'] == 'no_speech'
    response = client.post('/api/transcribe', files={'file': ('silent.wav', wav_bytes(np.zeros(16000), 16000))})
    assert response.json()['status'] == 'no_speech'


def test_model_failure_is_not_fake_success(monkeypatch):
    def fail(*args):
        raise RuntimeError('private filesystem detail')
    monkeypatch.setattr(main.transcriber, 'transcribe', fail)
    response = client.post('/api/transcribe', files={'file': ('voice.wav', recording())})
    assert response.status_code == 503
    assert 'private filesystem detail' not in response.text


def test_all_unclear_and_health():
    result = result_from_segments([review_segment(candidate(avg_logprob=-2))], 'en', 1)
    assert result['status'] == 'unclear'
    assert client.get('/health').json()['device'] == 'cpu'
