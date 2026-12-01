"""Explicit one-time download; recognition requests never initiate downloads."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT / 'models' / '.cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

if __name__ == '__main__':
    from huggingface_hub import snapshot_download
    destination = ROOT / 'models' / 'whisper-base'
    snapshot_download('Systran/faster-whisper-base', local_dir=str(destination),
                      allow_patterns=['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.*', 'preprocessor_config.json'])
    print(f'Model ready: {destination}')
