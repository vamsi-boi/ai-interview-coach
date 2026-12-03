"""AI Interview Coach: Flask entry point."""
import logging
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from coach import gemini, media, speech, vision
from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("interview-coach")

app = Flask(__name__)
app.config.from_object(Config)
CORS(app)
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def error(message, status=400):
    return jsonify({"success": False, "error": message}), status


@app.route("/")
def index():
    return render_template(
        "index.html",
        roles=Config.ROLES,
        difficulties=Config.DIFFICULTIES,
        ai_enabled=bool(Config.GEMINI_API_KEY),
    )


@app.route("/api/health")
def health():
    return jsonify({
        "success": True,
        "gemini_configured": bool(Config.GEMINI_API_KEY),
        "vision_backend": vision.backend_name(),
        "ffmpeg": bool(shutil.which("ffmpeg")),
    })


@app.route("/api/generate-question", methods=["POST"])
def generate_question():
    data = request.get_json(silent=True) or {}
    role = data.get("role") or Config.ROLES[0]
    difficulty = data.get("difficulty") if data.get("difficulty") in Config.DIFFICULTIES else "Medium"
    question, source = gemini.generate_question(Config.GEMINI_API_KEY, Config.MODEL_TEXT, role, difficulty)
    return jsonify({"success": True, "question": question, "source": source})


@app.route("/api/analyze-live-frame", methods=["POST"])
def analyze_live_frame():
    data = request.get_json(silent=True) or {}
    frame = data.get("frame")
    if not frame:
        return error("Missing 'frame' (base64 data URL)")
    try:
        img = vision.decode_data_url(frame)
    except ValueError as exc:
        return error(str(exc))
    return jsonify({"success": True, "feedback": vision.analyze_frame(img)})


def _audio_pipeline(wav_path, duration, question, role):
    if not wav_path:
        return {"transcript": "", "segments": []}, {"available": False, "reason": "The video has no audio track."}
    try:
        text, segments = speech.transcribe(wav_path, Config.WHISPER_MODEL)
    except ImportError:
        return {"transcript": "", "segments": []}, {
            "available": False, "reason": "faster-whisper is not installed."}
    metrics = speech.speaking_metrics(
        text, segments, duration, Config.IDEAL_WPM_RANGE, Config.LONG_PAUSE_SECONDS)
    delivery = speech.delivery_score(metrics)
    transcript_pack = {"transcript": text, "segments": segments, "metrics": metrics,
                       "delivery_score": delivery}
    try:
        coach = gemini.audio_coach(Config.GEMINI_API_KEY, Config.MODEL_TEXT, question, role, text, metrics)
        coach["source"] = "gemini"
    except gemini.GeminiUnavailable:
        coach = gemini.rule_based_audio_coach(metrics, delivery)
    except Exception as exc:  # keep the report even if the AI call fails
        log.exception("Gemini audio coaching failed")
        coach = gemini.rule_based_audio_coach(metrics, delivery)
        coach["summary"] = f"AI coaching failed ({exc.__class__.__name__}); showing delivery metrics only."
    return transcript_pack, coach


def _top_priority(summary):
    """Pick the most useful body-language fix from tracking data alone."""
    if summary.get("face_visible_percent", 0) < 50:
        return "Keep your face clearly visible and well lit for the whole answer."
    if summary.get("recurring_warnings"):
        return summary["recurring_warnings"][0]
    weakest = min(("eye_contact", "posture"), key=lambda k: summary.get(k, 100))
    if summary.get(weakest, 100) < 70:
        return "Look at the camera lens more often." if weakest == "eye_contact" else "Sit up straight with level shoulders."
    return "Good presence on camera. Keep it consistent."


def _video_pipeline(video_path, frames_dir, duration):
    starts = media.pick_clip_starts(duration, Config.N_CLIPS, Config.CLIP_DURATION)
    frames = media.extract_frames(
        video_path, frames_dir, starts, Config.CLIP_DURATION, Config.FRAMES_PER_CLIP, Config.FRAME_WIDTH)
    import cv2

    images = [cv2.imread(f) for f in frames]
    results = [vision.analyze_frame(img) for img in images if img is not None]
    summary = vision.summarize_frames(results)
    try:
        coach = gemini.video_coach(Config.GEMINI_API_KEY, Config.MODEL_VISION, frames, summary)
        coach["source"] = "gemini"
    except gemini.GeminiUnavailable:
        coach = {"available": True, "source": "tracking-only", "top_priority": _top_priority(summary)}
    except Exception:
        log.exception("Gemini video coaching failed")
        coach = {"available": True, "source": "tracking-only", "top_priority": _top_priority(summary)}
    coach["measured"] = summary
    return coach


@app.route("/api/analyze", methods=["POST"])
def analyze():
    upload = request.files.get("video")
    if not upload or not upload.filename:
        return error("Upload a video in the 'video' field")
    if not allowed_file(upload.filename):
        return error("Unsupported file type. Use MP4, MOV, WEBM, AVI or MKV.")

    question = request.form.get("question", "")
    role = request.form.get("role", "")
    job_dir = os.path.join(Config.UPLOAD_FOLDER, uuid.uuid4().hex)
    os.makedirs(job_dir)
    try:
        raw_path = os.path.join(job_dir, secure_filename(upload.filename))
        upload.save(raw_path)
        video_path = media.remux(raw_path, os.path.join(job_dir, "video.mp4"), Config.MAX_VIDEO_SECONDS)
        duration = media.get_duration(video_path)
        if duration < 1:
            return error("The video is too short to analyse.")
        wav_path = media.extract_audio(video_path, os.path.join(job_dir, "audio.wav"), Config.AUDIO_SAMPLE_RATE)

        with ThreadPoolExecutor(max_workers=2) as pool:
            audio_future = pool.submit(_audio_pipeline, wav_path, duration, question, role)
            video_future = pool.submit(_video_pipeline, video_path, os.path.join(job_dir, "frames"), duration)
            transcript_pack, audio_coach = audio_future.result()
            video_coach = video_future.result()

        return jsonify({"success": True, "result": {
            "duration_seconds": round(duration, 1),
            "transcript_pack": transcript_pack,
            "audio_coach": audio_coach,
            "video_coach": video_coach,
        }})
    except media.MediaError as exc:
        return error(f"Could not process the video: {exc}")
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


@app.errorhandler(413)
def too_large(_exc):
    return error("The video is larger than 100 MB.", 413)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    if os.environ.get("NGROK_TOKEN"):
        try:
            from pyngrok import ngrok

            ngrok.set_auth_token(os.environ["NGROK_TOKEN"])
            log.info("Public URL: %s", ngrok.connect(port).public_url)
        except ImportError:
            log.warning("NGROK_TOKEN is set but pyngrok is not installed")
    app.run(host="0.0.0.0", port=port, debug=debug)
