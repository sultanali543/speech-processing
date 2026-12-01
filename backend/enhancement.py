"""Pretrained speech enhancement; preserves length and original sample rate."""
from math import gcd
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.signal import resample_poly

MODEL = Path(__file__).resolve().parents[1] / 'models' / 'gtcrn_simple.onnx'
_lock = Lock()
_denoiser = None


def enhance_audio(samples, rate, strength=1.0):
    global _denoiser
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Strength must be between zero and one.')
    if strength == 0 or not np.any(samples):
        return samples.copy()
    with _lock:
        if _denoiser is None:
            if not MODEL.is_file():
                raise RuntimeError('Run scripts/download_denoiser.py to install the speech enhancement model.')
            import sherpa_onnx as so
            config = so.OfflineSpeechDenoiserConfig(model=so.OfflineSpeechDenoiserModelConfig(
                gtcrn=so.OfflineSpeechDenoiserGtcrnModelConfig(model=str(MODEL)),
                num_threads=2, provider='cpu'))
            if not config.validate():
                raise RuntimeError('Invalid speech enhancement model configuration.')
            _denoiser = so.OfflineSpeechDenoiser(config)
        channels = []
        for channel in samples.T:
            result = _denoiser(np.ascontiguousarray(channel, dtype=np.float32), rate)
            enhanced = np.asarray(result.samples, dtype=np.float32)
            if result.sample_rate != rate:
                divisor = gcd(rate, result.sample_rate)
                enhanced = resample_poly(enhanced, rate // divisor, result.sample_rate // divisor)
            enhanced = np.pad(enhanced[:len(channel)], (0, max(0, len(channel) - len(enhanced))))
            channels.append(strength * enhanced + (1 - strength) * channel)
    return np.clip(np.column_stack(channels), -1, 1).astype(np.float32)
