"""Video and audio processing with FFmpeg."""
import json
import os
import random
import subprocess


class MediaError(RuntimeError):
    """Raised when FFmpeg cannot process a file."""


def _run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise MediaError(result.stderr.strip().splitlines()[-1] if result.stderr else "FFmpeg failed")
    return result.stdout


def get_duration(path):
    """Return the duration of a media file in seconds."""
    out = _run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", path,
    ])
    try:
        return float(json.loads(out)["format"]["duration"])
    except (KeyError, ValueError, TypeError):
        return 0.0


def remux(path, out_path, max_seconds):
    """Re-encode the upload into a clean MP4 (browser WebM recordings often lack duration metadata)."""
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", path, "-t", str(max_seconds),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
        "-c:a", "aac", "-movflags", "+faststart", out_path,
    ])
    return out_path


def extract_audio(path, out_path, sample_rate=16000):
    """Extract a mono WAV track. Returns None if the video has no audio."""
    try:
        _run([
            "ffmpeg", "-y", "-v", "error", "-i", path, "-vn",
            "-ac", "1", "-ar", str(sample_rate), "-f", "wav", out_path,
        ])
    except MediaError:
        return None
    return out_path if os.path.getsize(out_path) > 1024 else None


def pick_clip_starts(duration, n_clips, clip_duration, seed=None):
    """Choose evenly spread, slightly randomised clip start times."""
    if duration <= clip_duration:
        return [0.0]
    rng = random.Random(seed)
    usable = duration - clip_duration
    n = max(1, min(n_clips, int(duration // clip_duration)))
    segment = usable / n
    return [round(i * segment + rng.uniform(0, segment), 2) for i in range(n)]


def extract_frames(path, out_dir, starts, clip_duration, frames_per_clip, width):
    """Save JPEG frames spread across each clip. Returns the list of frame paths."""
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    for ci, start in enumerate(starts):
        for fi in range(frames_per_clip):
            t = start + clip_duration * (fi + 0.5) / frames_per_clip
            out = os.path.join(out_dir, f"clip{ci}_frame{fi}.jpg")
            try:
                _run([
                    "ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", path,
                    "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "3", out,
                ])
            except MediaError:
                continue
            if os.path.exists(out):
                frames.append(out)
    return frames
