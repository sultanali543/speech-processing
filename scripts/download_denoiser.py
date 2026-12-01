"""Download the pretrained GTCRN CPU denoiser (no training)."""
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'models' / 'gtcrn_simple.onnx'
URL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx'

if __name__ == '__main__':
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        partial = DEST.with_suffix('.partial')
        urlretrieve(URL, partial)
        partial.replace(DEST)
    print(f'Denoiser ready: {DEST}')
