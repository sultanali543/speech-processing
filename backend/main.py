"""Frontend-ready local HTTP API. Audio is processed in memory, never persisted."""
import logging
import time
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.audio import MAX_BYTES, clean_audio, read_audio, recognition_audio, wav_bytes
from backend.transcription import MODEL_DIR, Transcriber
from backend.enhancement import MODEL as DENOISER_MODEL, enhance_audio

app = FastAPI(title='Audio Cleaner and Transcriber', version='0.1.0')
FRONTEND = Path(__file__).resolve().parents[1] / 'frontend'
app.mount('/static', StaticFiles(directory=str(FRONTEND)), name='static')


@app.get('/', include_in_schema=False)
def homepage():
    return FileResponse(FRONTEND / 'index.html')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
                   allow_methods=['GET', 'POST'], allow_headers=['Content-Type'],
                   expose_headers=['Content-Disposition', 'X-Processing-Seconds'])
transcriber = Transcriber()
log = logging.getLogger(__name__)


async def process_clean(samples, rate, strength, method):
    try:
        function = enhance_audio if method == 'speech' else clean_audio
        return await run_in_threadpool(function, samples, rate, strength)
    except Exception as exc:
        log.exception('Audio enhancement failed')
        raise HTTPException(503, 'Audio enhancement unavailable. Check the denoiser installation and server log.') from exc


async def load_upload(file):
    try:
        content = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, 'File is too large. Maximum upload size is 30 MB.')
    try:
        return await run_in_threadpool(read_audio, content)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get('/health')
def health():
    return {'status': 'ok', 'device': 'cpu', 'model_ready': (MODEL_DIR / 'model.bin').exists(),
            'denoiser_ready': DENOISER_MODEL.is_file(),
            'max_duration_seconds': 180, 'max_upload_mb': 30}


@app.post('/api/clean')
async def clean(file: Annotated[UploadFile, File()],
                strength: Annotated[float, Form(ge=0, le=1)] = 0.85,
                method: Annotated[Literal['speech', 'spectral'], Form()] = 'speech'):
    started = time.perf_counter()
    samples, rate = await load_upload(file)
    cleaned = await process_clean(samples, rate, strength, method)
    content = await run_in_threadpool(wav_bytes, cleaned, rate)
    return Response(content, media_type='audio/wav', headers={
        'Content-Disposition': 'attachment; filename="cleaned.wav"',
        'X-Processing-Seconds': f'{time.perf_counter() - started:.3f}'})


@app.post('/api/transcribe')
async def transcribe(file: Annotated[UploadFile, File()],
                     source: Annotated[Literal['original', 'cleaned'], Form()] = 'original',
                     language: Annotated[Literal['en', 'ur', 'hi', 'auto'], Form()] = 'en',
                     strength: Annotated[float, Form(ge=0, le=1)] = 0.85,
                     method: Annotated[Literal['speech', 'spectral'], Form()] = 'speech',
                     output: Annotated[Literal['json', 'txt'], Form()] = 'json'):
    started = time.perf_counter()
    samples, rate = await load_upload(file)
    if source == 'cleaned':
        samples = await process_clean(samples, rate, strength, method)
    audio = await run_in_threadpool(recognition_audio, samples, rate)
    try:
        result = await run_in_threadpool(transcriber.transcribe, audio, None if language == 'auto' else language)
    except Exception as exc:
        log.exception('Speech recognition failed')
        raise HTTPException(503, 'Transcription unavailable. Check the installed model and server log; no transcript was produced.') from exc
    result['processing_seconds'] = round(time.perf_counter() - started, 3)
    result['source'] = source
    if output == 'txt':
        body = f"{result['message']}\n\n{result['text']}\n\n{result['warning']}\n"
        return Response(body, media_type='text/plain; charset=utf-8', headers={
            'Content-Disposition': 'attachment; filename="transcript.txt"'})
    return result
