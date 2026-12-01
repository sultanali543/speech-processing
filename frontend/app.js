'use strict';
const $ = id => document.getElementById(id);
let file = null, cleanedBlob = null, transcriptFile = null, transcriptLabel = "", busy = false;
const urls = {};
function setUrl(key, blob) { if (urls[key]) URL.revokeObjectURL(urls[key]); urls[key] = URL.createObjectURL(blob); return urls[key]; }
function status(text, error = false) { $('status').textContent = text; $('status').classList.toggle('error', error); }
function lock(value) { busy = value; ['file','transcript-file','strength','language','use-cleaned'].forEach(id => $(id).disabled = value); $('clean').disabled = value || !file; $('transcribe').disabled = value || !transcriptFile; }
function clearTranscript() { $('transcript-result').hidden = true; $('transcript-empty').hidden = false; $('segments').replaceChildren(); if(urls.text){ URL.revokeObjectURL(urls.text); delete urls.text; } $('download-text').removeAttribute('href'); }
function clearCleaned() { cleanedBlob = null; $('clean-result').hidden = true; $('cleaned').pause(); $('cleaned').removeAttribute('src'); $('download-audio').removeAttribute('href'); if(urls.cleaned){URL.revokeObjectURL(urls.cleaned); delete urls.cleaned;} }
function chooseFile(candidate) {
  if (busy || !candidate) return;
  file = null; clearCleaned(); $('original').pause(); $('original').removeAttribute('src');
  if(urls.original){ URL.revokeObjectURL(urls.original); delete urls.original; }
  $('file-info').textContent = 'No recording selected';
  if(!/\.(wav|mp3)$/i.test(candidate.name)) { lock(false); status('Please choose a WAV or MP3 file.', true); return; }
  if(!candidate.size || candidate.size > 30*1024*1024) { lock(false); status('Choose a non-empty WAV or MP3 recording smaller than 30 MB.', true); return; }
  file = candidate; $('file-info').textContent = `${file.name} · ${(file.size/1024/1024).toFixed(2)} MB`; $('original').src = setUrl('original', file); lock(false); status('Recording ready. Clean the audio or create a transcript.');
}
$('file').addEventListener('change', e => chooseFile(e.target.files[0]));
$('dropzone').addEventListener('dragover', e => {e.preventDefault(); if(!busy) $('dropzone').classList.add('drag');});
$('dropzone').addEventListener('dragleave', () => $('dropzone').classList.remove('drag'));
$('dropzone').addEventListener('drop', e => {e.preventDefault(); $('dropzone').classList.remove('drag'); chooseFile(e.dataTransfer.files[0]);});
$('strength').addEventListener('input', () => { $('strength-value').textContent = `${Math.round(Number($('strength').value)*100)}%`; clearCleaned(); });
$('language').addEventListener('change', clearTranscript);
function chooseTranscript(candidate, label) {
  if (busy || !candidate) return;
  if (!/\.(wav|mp3)$/i.test(candidate.name) || !candidate.size || candidate.size > 30*1024*1024) {
    status('Choose a non-empty WAV or MP3 file smaller than 30 MB. The previous transcription selection has been kept.', true); return;
  }
  transcriptFile = candidate; transcriptLabel = label || candidate.name; clearTranscript();
  $('transcript-file-info').textContent = `Selected for transcription: ${transcriptLabel}`;
  $('transcript-audio').pause(); $('transcript-audio').src = setUrl('transcript',candidate);
  lock(false); status('Transcription recording selected. Choose its language and click Create transcript.');
}
$('transcript-file').addEventListener('change', e => chooseTranscript(e.target.files[0]));
$('transcript-dropzone').addEventListener('dragover', e => {e.preventDefault();});
$('transcript-dropzone').addEventListener('drop', e => {e.preventDefault(); chooseTranscript(e.dataTransfer.files[0]);});
$('use-cleaned').addEventListener('click', () => {
  if (!cleanedBlob || busy) return;
  chooseTranscript(new File([cleanedBlob], 'cleaned.wav', {type:'audio/wav'}), `Cleaned copy of ${file.name}`);
  $('transcript-file').value = '';
  $('transcript-audio').scrollIntoView({behavior:'smooth',block:'center'});
});
async function checkedFetch(url, body) {
  const response = await fetch(url, {method:'POST', body});
  if(!response.ok){ let message = 'Processing failed. Check the backend terminal.'; try {const data = await response.json(); if(typeof data.detail === 'string') message = data.detail; else if(Array.isArray(data.detail)) message = data.detail.map(item => item.msg).join('; ');} catch {} throw new Error(message); }
  return response;
}
$('clean').addEventListener('click', async () => {
  if(!file || busy) return;
  clearCleaned(); lock(true); status('Cleaning your recording… Please wait.');
  try {
    const body = new FormData(); body.append('file',file); body.append('strength',$('strength').value); body.append('method','speech');
    const response = await checkedFetch('/api/clean',body); cleanedBlob = await response.blob();
    const url = setUrl('cleaned',cleanedBlob); $('cleaned').src = url; $('download-audio').href = url; $('clean-result').hidden = false;
    $('clean-time').textContent = `${response.headers.get('X-Processing-Seconds') || '—'} s`; status('Cleaned audio is ready. Compare it with your original before downloading.');
  } catch(error) { status(error.message === 'Failed to fetch' ? 'Backend is not reachable. Keep the Ubuntu server running and try again.' : error.message, true); }
  finally {lock(false);}
});
$('transcribe').addEventListener('click', async () => {
  if(!transcriptFile || busy) return;
  const selectedAudio = transcriptFile; const selectedLabel = transcriptLabel;
  clearTranscript(); lock(true); status('Creating your transcript… The first request may take longer while the model loads.');
  try {
    // Send the selected bytes as-is. 'original' means no second backend cleaning pass.
    const body = new FormData(); body.append('file',selectedAudio,selectedAudio.name); body.append('language',$('language').value); body.append('source','original'); body.append('output','json');
    const result = await (await checkedFetch('/api/transcribe',body)).json();
    $('transcript-message').textContent = result.message; $('transcript-message').classList.toggle('unclear',result.status !== 'ok');
    for (const segment of result.segments) {
      const row = document.createElement('div'); row.className = `segment ${segment.status}`;
      const timestamp = document.createElement('button'); timestamp.textContent = `${segment.start.toFixed(2)}–${segment.end.toFixed(2)} s`; timestamp.setAttribute('aria-label',`Play audio at ${segment.start} seconds`);
      timestamp.addEventListener('click', () => { const player = $('transcript-audio'); player.currentTime = segment.start; player.play().catch(() => {}); });
      const words = document.createElement('span'); words.className='words'; words.dir='auto'; words.textContent=segment.text; row.append(timestamp,words); $('segments').append(row);
    }
    $('warning').textContent = result.warning; $('transcribe-time').textContent = `${result.processing_seconds} s · ${selectedLabel}`;
    $('download-text').href = setUrl('text',new Blob([`${result.message}\n\n${result.text}\n\n${result.warning}\n`],{type:'text/plain;charset=utf-8'}));
    $('transcript-empty').hidden=true; $('transcript-result').hidden=false; status(result.status === 'ok' ? 'Transcript ready. Listen and review the words.' : 'Review needed: some or all speech could not be transcribed reliably.');
  } catch(error) {status(error.message === 'Failed to fetch' ? 'Backend is not reachable. Keep the Ubuntu server running and try again.' : error.message,true);}
  finally {lock(false);}
});
fetch('/health').then(r => {if(!r.ok) throw new Error(); return r.json();}).then(data => {$('health').textContent = data.model_ready && data.denoiser_ready ? 'Local backend ready' : 'Model setup incomplete';}).catch(() => {$('health').textContent='Backend unavailable';});

