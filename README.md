# ClearVoice: Audio Noise Reduction and Speech Transcription

Local semester project with a browser interface and a CPU-only FastAPI backend.
Upload WAV or MP3 audio, reduce noise, compare playback, and create timestamped transcripts.
Pretrained Whisper base and GTCRN models are used; no model training is required.

## Run locally

Open Ubuntu and change to your project checkout, then run:

```bash
cd "/path/to/clearvoice-speech-processing"
bash scripts/start_linux.sh
```

Open http://localhost:8000 in the Windows browser. Keep the terminal open.
Stop with Ctrl+C. Restart after backend changes; refresh the browser after frontend changes.
The API reference remains at http://localhost:8000/docs.
The regular start command uses port 8000. Set `PORT=8001` before the command if
another local server is already using port 8000.

## Fresh Ubuntu setup

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/download_model.py
python scripts/download_denoiser.py
python -m pytest -q
bash scripts/start_linux.sh
```

Run these commands from the project directory. Downloads are needed during setup;
audio processing uses local models and does not send recordings to a cloud service.
This laptop's native Windows environment was blocked by Smart App Control. Use
Ubuntu rather than the Windows `.venv`. Do not disable Windows security to run it.

## Interface

1. Select or drop a WAV or MP3 file (0.1-180 seconds, under 30 MB, mono/stereo, 8-96 kHz).
2. Click Clean audio. Default strength is 85%; higher strength may affect speech.
3. Compare the original and cleaned players; download WAV if useful.
4. Select English, Urdu, Hindi, or automatic detection for transcription.
5. Upload a separate WAV or MP3 in the transcription section. It does not require cleaning.
   Alternatively, click Use this cleaned audio for transcription under the cleaning
   result. This copies the exact cleaned bytes into the independent transcription
   selection; later changes to cleaning do not replace that selection.
6. Create a transcript. Click its timestamps to replay the matching audio.
7. Download TXT; uncertainty markers remain in the exported text.

Changing a cleaning file or strength clears only the cleaning result. Changing the
transcription file or language clears only the transcript. Each section has its own
file and playback. The selected transcription filename is always shown.
WAV and MP3 inputs are supported in both sections. Cleaned audio is downloaded as WAV. Renaming other formats does not convert them.

## Implementation

- `backend/audio.py`: WAV validation, resampling, spectral-gating baseline.
- `backend/enhancement.py`: pretrained GTCRN CPU denoiser and dry/wet mix.
- `backend/transcription.py`: Whisper inference and heuristic segment review.
- `backend/main.py`: HTTP endpoints and static frontend serving.
- `frontend/`: HTML, CSS and JavaScript; no Node build step required.
- `tests/`: audio, request validation, review policy and enhancement checks.

## Validation and limitations

29 automated tests passed in Ubuntu. Browser verification covered WAV and MP3 upload,
cleaning, independent transcription, cleaned-audio transcription, and TXT download.
On the tested 9.17-second
recording, browser requests took about 6.5 seconds for cleaning and 14.3 seconds for
transcription; these are individual observations, not general performance benchmarks.

The user reported audible improvement for fan noise and insufficient improvement
for cup clinks. The processing algorithm was retained at the user's request.
Abrupt or overlapping noises may remain. The model internally works at 16 kHz;
output is resampled to the input rate, without restoring lost high frequencies.

Uncertainty filtering retains the recognized words in a segment when only some
words have low confidence. Only those uncertain word spans are replaced with
`[Awaaz wazeh nahi]`; the segment is marked partial. Segment-wide warning signals
such as strong non-speech evidence or repetitive output can still suppress the
whole segment. The opening of the user's Urdu narration was checked: the old
policy hid 0-3.90 seconds and 4.58-8.86 seconds because of one low-confidence word
in each. The corrected policy retains the other words in both segments.

Uncertainty filtering is heuristic: accepted output may still be wrong, and clear
speech can be rejected. No speech/noise-only detection is guaranteed. Model output
is not a human reference. A larger, manually transcribed evaluation dataset and
formal WER measurements remain outstanding. Urdu and Hindi are selectable but
have not yet been separately evaluated in this project.

Recordings are processed in memory by the API. Downloaded files and manually saved
sample outputs remain on disk until the user deletes them. Keep consented audio
and exclude real customer information from demos.

## Model references

- https://github.com/SYSTRAN/faster-whisper
- https://github.com/k2-fsa/sherpa-onnx
- https://github.com/Xiaobin-Rong/gtcrn
