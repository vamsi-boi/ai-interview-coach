"""Speech transcription (Faster-Whisper) and delivery metrics."""
import re

FILLER_WORDS = [
    "um", "uh", "erm", "ah", "hmm", "like", "you know", "basically",
    "actually", "literally", "sort of", "kind of", "i mean", "so yeah",
]

_model_cache = {}


def _load_model(name):
    if name not in _model_cache:
        from faster_whisper import WhisperModel  # imported lazily: heavy dependency

        try:
            _model_cache[name] = WhisperModel(name, device="cuda", compute_type="float16")
        except Exception:
            _model_cache[name] = WhisperModel(name, device="cpu", compute_type="int8")
    return _model_cache[name]


def transcribe(wav_path, model_name="base"):
    """Return (full_text, segments) where each segment has start, end and text."""
    model = _load_model(model_name)
    segments, _info = model.transcribe(wav_path, beam_size=5, vad_filter=True)
    segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    text = " ".join(s["text"] for s in segs).strip()
    return text, segs


def count_fillers(text):
    """Count filler words and phrases (whole words only, case-insensitive)."""
    lowered = text.lower()
    counts = {}
    for filler in FILLER_WORDS:
        n = len(re.findall(r"\b" + re.escape(filler) + r"\b", lowered))
        if n:
            counts[filler] = n
    return counts


def word_count(text):
    return len(re.findall(r"[A-Za-z0-9']+", text))


def speaking_metrics(text, segments, total_seconds, ideal_wpm=(120, 160), long_pause=2.0):
    """Compute pace, filler usage and pauses from a transcript."""
    words = word_count(text)
    spoken_seconds = sum(max(0.0, s["end"] - s["start"]) for s in segments) or total_seconds
    wpm = round(words / (spoken_seconds / 60.0), 1) if spoken_seconds > 0 else 0.0

    pauses = []
    for prev, nxt in zip(segments, segments[1:]):
        gap = nxt["start"] - prev["end"]
        if gap >= long_pause:
            pauses.append({"at": round(prev["end"], 1), "seconds": round(gap, 1)})

    fillers = count_fillers(text)
    filler_total = sum(fillers.values())
    filler_rate = round(100.0 * filler_total / words, 1) if words else 0.0

    low, high = ideal_wpm
    if wpm == 0:
        pace = "no speech detected"
    elif wpm < low:
        pace = "too slow"
    elif wpm > high:
        pace = "too fast"
    else:
        pace = "good"

    return {
        "word_count": words,
        "speaking_seconds": round(spoken_seconds, 1),
        "wpm": wpm,
        "pace_verdict": pace,
        "ideal_wpm_range": list(ideal_wpm),
        "fillers": fillers,
        "filler_total": filler_total,
        "filler_rate_percent": filler_rate,
        "long_pauses": pauses,
    }


def delivery_score(metrics):
    """A 0-100 score for delivery based on pace, fillers and pauses."""
    if metrics["word_count"] == 0:
        return 0
    score = 100.0
    low, high = metrics["ideal_wpm_range"]
    wpm = metrics["wpm"]
    if wpm < low:
        score -= min(30, (low - wpm) * 0.6)
    elif wpm > high:
        score -= min(30, (wpm - high) * 0.6)
    score -= min(35, metrics["filler_rate_percent"] * 5)
    score -= min(15, len(metrics["long_pauses"]) * 5)
    return int(max(0, round(score)))
