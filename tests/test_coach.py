"""Tests for the parts that run without a GPU, API key or Whisper model."""
import base64
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coach import media, speech, vision  # noqa: E402


def test_count_fillers_whole_words_only():
    counts = speech.count_fillers("Um, I like Python. I, uh, basically liked it. Likely not.")
    assert counts == {"um": 1, "uh": 1, "like": 1, "basically": 1}


def test_speaking_metrics_pace_and_pauses():
    segments = [
        {"start": 0.0, "end": 10.0, "text": "word " * 25},
        {"start": 13.0, "end": 20.0, "text": "word " * 15},
    ]
    text = " ".join(s["text"] for s in segments)
    m = speech.speaking_metrics(text, segments, total_seconds=20)
    assert m["word_count"] == 40
    assert m["wpm"] == round(40 / (17 / 60), 1)
    assert m["long_pauses"] == [{"at": 10.0, "seconds": 3.0}]
    assert m["pace_verdict"] == "good"


def test_delivery_score_penalises_fillers():
    clean = speech.speaking_metrics("I led the project " * 20, [{"start": 0, "end": 30, "text": ""}], 30)
    messy = speech.speaking_metrics("um like I led uh " * 20, [{"start": 0, "end": 30, "text": ""}], 30)
    assert speech.delivery_score(clean) > speech.delivery_score(messy)


def test_delivery_score_zero_without_speech():
    m = speech.speaking_metrics("", [], 10)
    assert speech.delivery_score(m) == 0


def test_clip_starts_stay_inside_video():
    starts = media.pick_clip_starts(60, 3, 5.0, seed=1)
    assert len(starts) == 3
    assert all(0 <= s <= 55 for s in starts)
    assert starts == sorted(starts)
    assert media.pick_clip_starts(3, 3, 5.0) == [0.0]


def test_analyze_frame_without_face_warns():
    img = np.full((360, 640, 3), 128, dtype=np.uint8)
    result = vision.analyze_frame(img)
    assert result["face_detected"] is False
    # "No face detected" with a face model; an install hint when none is available
    assert any("No face" in w for w in result["warnings"])


def test_dark_frame_gets_lighting_warning():
    img = np.full((360, 640, 3), 10, dtype=np.uint8)
    result = vision.analyze_frame(img)
    assert any("dark" in w for w in result["warnings"])


def test_decode_data_url_round_trip():
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    assert vision.decode_data_url(url).shape == (20, 30, 3)
