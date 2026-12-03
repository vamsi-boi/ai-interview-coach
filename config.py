"""Central configuration for AI Interview Coach."""
import os
import tempfile

from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or os.urandom(24).hex()

    # Uploads
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER", os.path.join(tempfile.gettempdir(), "interview_uploads")
    )
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 100 * 1024 * 1024))  # 100 MB
    ALLOWED_EXTENSIONS = {"mp4", "mov", "webm", "avi", "mkv"}

    # Processing settings
    N_CLIPS = 3                 # Number of clips sampled from the video
    CLIP_DURATION = 5.0         # Seconds per clip
    FRAMES_PER_CLIP = 2         # Frames taken from each clip for vision analysis
    MAX_VIDEO_SECONDS = 120     # Longer videos are trimmed to this length
    FRAME_WIDTH = 640           # Frames are downscaled to this width
    AUDIO_SAMPLE_RATE = 16000   # 16 kHz mono WAV for Whisper

    # Speech analysis
    WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
    IDEAL_WPM_RANGE = (120, 160)
    LONG_PAUSE_SECONDS = 2.0

    # Gemini models
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
    MODEL_TEXT = os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
    MODEL_VISION = os.environ.get("GEMINI_VISION_MODEL", "gemini-2.5-flash")

    ROLES = [
        "Software Engineer",
        "Data Analyst",
        "Data Scientist",
        "Machine Learning Engineer",
        "Product Manager",
        "Cybersecurity Analyst",
        "General / HR",
    ]
    DIFFICULTIES = ["Easy", "Medium", "Hard"]
