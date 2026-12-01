"""CPU recognition with conservative, explicitly heuristic abstention."""
import os
from pathlib import Path
from threading import Lock

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / 'models' / 'whisper-base'
from backend.quality import UNCLEAR, LIMITATION, review_segment, result_from_segments


class Transcriber:
    def __init__(self):
        self.model = None
        self.lock = Lock()

    def transcribe(self, audio, language='en'):
        if np.max(np.abs(audio), initial=0) < 1e-5:
            return result_from_segments([], language, len(audio) / 16000)
        with self.lock:
            if self.model is None:
                if not (MODEL_DIR / 'model.bin').exists():
                    raise RuntimeError('Speech model is not installed. Run scripts/download_model.py first.')
                from faster_whisper import WhisperModel
                self.model = WhisperModel(str(MODEL_DIR), device='cpu', compute_type='int8',
                                          cpu_threads=min(4, os.cpu_count() or 2), local_files_only=True)
            raw, info = self.model.transcribe(
                audio, language=language, beam_size=5, temperature=0,
                vad_filter=True, vad_parameters={'min_silence_duration_ms': 500},
                word_timestamps=True, condition_on_previous_text=False,
                # Preserve uncertain output for our review layer instead of silent skipping.
                no_speech_threshold=None,
            )
            segments = [review_segment(segment) for segment in raw]
        return result_from_segments(segments, info.language, len(audio) / 16000)
