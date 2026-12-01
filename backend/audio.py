"""WAV validation and conservative spectral-gating noise reduction."""
from io import BytesIO
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

MAX_BYTES = 30 * 1024 * 1024
MAX_SECONDS = 180


def read_audio(content: bytes):
    if not content or len(content) > MAX_BYTES:
        raise ValueError('Upload a non-empty WAV or MP3 file smaller than 30 MB.')
    try:
        with sf.SoundFile(BytesIO(content)) as audio:
            if audio.format not in ('WAV', 'WAVEX', 'MP3'):
                raise ValueError('Only WAV and MP3 recordings are supported.')
            if not 8000 <= audio.samplerate <= 96000 or audio.channels not in (1, 2):
                raise ValueError('Use mono/stereo audio with an 8-96 kHz sample rate.')
            duration = len(audio) / audio.samplerate
            if not 0.1 <= duration <= MAX_SECONDS:
                raise ValueError('Recording must be between 0.1 seconds and 3 minutes.')
            samples = audio.read(frames=MAX_SECONDS * audio.samplerate + 1, dtype='float32', always_2d=True)
            rate = audio.samplerate
            if not 0.1 <= len(samples) / rate <= MAX_SECONDS:
                raise ValueError('Recording must be between 0.1 seconds and 3 minutes.')
    except (RuntimeError, sf.LibsndfileError) as exc:
        raise ValueError('This file is not a readable WAV or MP3 recording.') from exc
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1.01:
        raise ValueError('Audio contains invalid or out-of-range sample values.')
    return samples, rate


# Compatibility for existing callers reading generated WAV outputs.
read_wav = read_audio


def wav_bytes(samples, rate):
    output = BytesIO()
    sf.write(output, samples, rate, format='WAV', subtype='PCM_16')
    return output.getvalue()


def clean_audio(samples, rate, strength=0.7):
    """Estimate stationary noise from quiet frames; do not remove pauses."""
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be between zero and one.')
    if strength == 0 or not np.any(samples):
        return samples.copy()
    frame = min(1024, len(samples))
    overlap = frame * 3 // 4
    channels = []
    for channel in samples.T:
        _, _, spectrum = signal.stft(channel, fs=rate, nperseg=frame, noverlap=overlap)
        magnitude = np.abs(spectrum)
        # Exclude padded edge frames from noise estimation when possible.
        interior = magnitude[:, 2:-2] if magnitude.shape[1] > 8 else magnitude
        energy = np.mean(interior ** 2, axis=0)
        quiet = interior[:, energy <= np.quantile(energy, 0.2)]
        noise = np.median(quiet, axis=1, keepdims=True)
        gain = 1 - strength * np.minimum(1, (noise / (magnitude + 1e-9)) ** 1.5)
        gain = signal.convolve2d(gain, np.ones((3, 3)) / 9, mode='same', boundary='symm')
        _, restored = signal.istft(spectrum * gain, fs=rate, nperseg=frame, noverlap=overlap)
        channels.append(restored[:len(channel)])
    return np.clip(np.column_stack(channels), -1, 1).astype(np.float32)


def recognition_audio(samples, rate):
    # Averaging anti-phase stereo can cancel speech; prefer its louder channel then.
    mono = samples.mean(axis=1)
    channel_power = np.mean(samples ** 2, axis=0)
    if np.mean(mono ** 2) < 0.1 * np.max(channel_power):
        mono = samples[:, int(np.argmax(channel_power))]
    if rate != 16000:
        divisor = gcd(rate, 16000)
        mono = signal.resample_poly(mono, 16000 // divisor, rate // divisor)
    return np.ascontiguousarray(mono, dtype=np.float32)
