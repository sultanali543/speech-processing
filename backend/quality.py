"""Pure-Python transcript review policy; thresholds require real-audio calibration."""
import math

UNCLEAR = '[Awaaz wazeh nahi]'
LIMITATION = 'Automatic checks can miss recognition errors. Review the audio before relying on the text.'


def review_segment(segment):
    words = list(segment.words or [])
    reasons = []
    scores = [segment.no_speech_prob, segment.avg_logprob, segment.compression_ratio]
    scores.extend(word.probability for word in words)
    if not all(isinstance(score, (int, float)) and math.isfinite(score) for score in scores):
        reasons.append('invalid_confidence')
    else:
        if segment.no_speech_prob >= 0.6:
            reasons.append('possible_non_speech')
        if segment.avg_logprob < -0.8:
            reasons.append('low_recognition_confidence')
        if segment.compression_ratio > 2.4:
            reasons.append('repetitive_output')
    if not words:
        reasons.append('missing_word_confidence')
    text = segment.text.strip()
    if not text:
        reasons.append('empty_output')
    spans = []
    state = 'unclear' if reasons else 'accepted'
    if not reasons and any(word.probability < 0.35 for word in words):
        reasons.append('uncertain_words')
        parts = []
        previous_unclear = False
        kept = 0
        for word in words:
            if word.probability < 0.35:
                if not previous_unclear:
                    parts.append(' ' + UNCLEAR + ' ')
                    spans.append({'start':round(float(getattr(word,'start',segment.start)),2), 'end':round(float(getattr(word,'end',segment.end)),2)})
                else:
                    spans[-1]['end'] = round(float(getattr(word,'end',segment.end)),2)
                previous_unclear = True
            else:
                parts.append(word.word)
                kept += 1
                previous_unclear = False
        text = ''.join(parts).strip() if kept else UNCLEAR
        state = 'partial' if kept else 'unclear'
    elif reasons:
        text = UNCLEAR
    return {'start': round(float(segment.start), 2), 'end': round(float(segment.end), 2),
            'text': text, 'status': state, 'reasons': reasons, 'unclear_spans': spans}


def result_from_segments(segments, language, duration):
    accepted = sum(item['status'] == 'accepted' for item in segments)
    usable = sum(item['status'] in ('accepted', 'partial') for item in segments)
    if not segments:
        status, message = 'no_speech', 'Speech detect nahi hui ya audio saaf samajh nahi aa rahi.'
    elif not usable:
        status, message = 'unclear', 'Audio saaf samajh nahi aa rahi. Saaf recording upload karein.'
    elif accepted < len(segments):
        status, message = 'partial', 'Kuch hissay wazeh nahi hain. Mark kiye huay hissay dobara sunein.'
    else:
        status, message = 'ok', 'Transcript tayyar hai. Audio ke saath review karein.'
    text = '\n'.join(f"[{s['start']:.2f} - {s['end']:.2f}] {s['text']}" for s in segments)
    return dict(status=status, message=message, language=language, duration_seconds=round(duration, 2),
                segments=segments, text=text, warning=LIMITATION)
