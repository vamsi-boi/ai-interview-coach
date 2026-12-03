"""Frame-level body-language analysis.

Uses MediaPipe Face Mesh and Pose when the legacy `mediapipe.solutions` API is
available (mediapipe==0.10.14). Falls back to OpenCV Haar cascades otherwise,
so the app still gives feedback without MediaPipe.
"""
import base64
import math

import cv2
import numpy as np

try:  # MediaPipe legacy solutions API
    import mediapipe as mp

    _MP = mp.solutions if hasattr(mp, "solutions") else None
except ImportError:  # pragma: no cover
    _MP = None

_face_mesh = None
_pose = None
_cascades = {}


class VisionUnavailable(RuntimeError):
    """Raised when neither MediaPipe nor OpenCV face models can be loaded."""


def backend_name():
    if _MP:
        return "mediapipe"
    return "opencv" if _cascade("haarcascade_frontalface_default.xml") is not None else "none"


def decode_data_url(data_url):
    """Decode a `data:image/jpeg;base64,...` string into a BGR image."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(data_url), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def _clamp(v, lo=0, hi=100):
    return int(max(lo, min(hi, round(v))))


def _lighting(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if mean < 60:
        return mean, "Your face is too dark. Face a window or a lamp."
    if mean > 200:
        return mean, "The image is overexposed. Reduce the light behind or on you."
    return mean, None


# --------------------------------------------------------------------------- MediaPipe

def _get_mp_models():
    global _face_mesh, _pose
    if _face_mesh is None:
        _face_mesh = _MP.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5,
        )
        _pose = _MP.pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    return _face_mesh, _pose


def _iris_offset(lm, iris, inner, outer):
    """Horizontal iris position within the eye: 0 = centred, 1 = at a corner."""
    ex1, ex2 = lm[inner].x, lm[outer].x
    width = abs(ex2 - ex1) or 1e-6
    centre = (ex1 + ex2) / 2
    return min(1.0, abs(lm[iris].x - centre) / (width / 2))


def _analyze_mediapipe(img):
    face_mesh, pose = _get_mp_models()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    face = face_mesh.process(rgb)
    body = pose.process(rgb)

    if not face.multi_face_landmarks:
        return None
    lm = face.multi_face_landmarks[0].landmark

    # Head yaw: nose tip offset from the midpoint of the cheeks
    left, right, nose = lm[234], lm[454], lm[1]
    face_w = abs(right.x - left.x) or 1e-6
    yaw = abs(nose.x - (left.x + right.x) / 2) / face_w          # 0 = facing camera
    # Head pitch: nose relative to eyes and chin
    eyes_y = (lm[33].y + lm[263].y) / 2
    pitch = abs((nose.y - eyes_y) / ((lm[152].y - eyes_y) or 1e-6) - 0.45)

    gaze = (_iris_offset(lm, 468, 133, 33) + _iris_offset(lm, 473, 362, 263)) / 2
    eye_contact = 100 - yaw * 160 - gaze * 60 - pitch * 80

    # Expression: mouth width relative to face width, and mouth openness
    mouth_w = abs(lm[291].x - lm[61].x) / face_w
    mouth_open = abs(lm[14].y - lm[13].y) / face_w
    if mouth_w > 0.42:
        emotion = "smiling"
    elif mouth_open > 0.06:
        emotion = "speaking"
    elif yaw > 0.15:
        emotion = "distracted"
    else:
        emotion = "focused"

    posture = 70.0
    shoulders_visible = False
    if body.pose_landmarks:
        p = body.pose_landmarks.landmark
        ls, rs = p[11], p[12]
        if ls.visibility > 0.5 and rs.visibility > 0.5:
            shoulders_visible = True
            tilt = math.degrees(math.atan2(abs(ls.y - rs.y), abs(ls.x - rs.x) or 1e-6))
            shoulder_mid_x = (ls.x + rs.x) / 2
            lean = abs(p[0].x - shoulder_mid_x) / (abs(ls.x - rs.x) or 1e-6)
            posture = 100 - tilt * 4 - lean * 60

    face_cx = (left.x + right.x) / 2
    return {
        "eye_contact": eye_contact,
        "posture": posture,
        "emotion": emotion,
        "face_width": face_w,
        "face_center_x": face_cx,
        "face_top_y": lm[10].y,
        "shoulders_visible": shoulders_visible,
        "smiling": emotion == "smiling",
    }


# --------------------------------------------------------------------------- OpenCV fallback

def _cascade(name):
    """Load a Haar cascade bundled with opencv-python. Returns None if it is missing."""
    if name not in _cascades:
        folder = getattr(getattr(cv2, "data", None), "haarcascades", "")
        clf = cv2.CascadeClassifier(folder + name) if folder else None
        _cascades[name] = clf if clf is not None and not clf.empty() else None
    return _cascades[name]


def _analyze_opencv(img):
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    h, w = gray.shape
    if _cascade("haarcascade_frontalface_default.xml") is None:
        raise VisionUnavailable("No face model found. Install mediapipe==0.10.14 or opencv-python 4.x.")
    faces = _cascade("haarcascade_frontalface_default.xml").detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(w // 10, w // 10)
    )
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    roi = gray[y:y + fh, x:x + fw]

    eye_model, smile_model = _cascade("haarcascade_eye.xml"), _cascade("haarcascade_smile.xml")
    eyes = eye_model.detectMultiScale(roi[: fh // 2], 1.1, 6) if eye_model is not None else []
    smiles = smile_model.detectMultiScale(roi[fh // 2:], 1.7, 20) if smile_model is not None else []
    face_cx = (x + fw / 2) / w
    # A frontal face with both eyes visible means the person is looking toward the camera
    eye_contact = 55 + min(len(eyes), 2) * 20 - abs(face_cx - 0.5) * 60
    smiling = len(smiles) > 0
    return {
        "eye_contact": eye_contact,
        "posture": 75 - abs(face_cx - 0.5) * 50,
        "emotion": "smiling" if smiling else "focused",
        "face_width": fw / w,
        "face_center_x": face_cx,
        "face_top_y": y / h,
        "shoulders_visible": (y + fh * 1.6) < h,
        "smiling": smiling,
    }


# --------------------------------------------------------------------------- Public API

def analyze_frame(img):
    """Score one BGR frame. Returns eye contact, posture, engagement, emotion and warnings."""
    brightness, light_warning = _lighting(img)
    try:
        raw = _analyze_mediapipe(img) if _MP else _analyze_opencv(img)
    except VisionUnavailable as exc:
        return {
            "face_detected": False, "tracking_available": False, "eye_contact": 0, "posture": 0,
            "engagement": 0, "emotion": "unavailable", "confidence": 0,
            "brightness": round(brightness),
            "warnings": [str(exc)] + ([light_warning] if light_warning else []),
        }

    if raw is None:
        return {
            "face_detected": False, "eye_contact": 0, "posture": 0, "engagement": 0,
            "emotion": "not visible", "confidence": 0, "brightness": round(brightness),
            "warnings": ["No face detected. Sit in front of the camera."]
            + ([light_warning] if light_warning else []),
        }

    warnings = []
    eye = _clamp(raw["eye_contact"])
    posture = raw["posture"]

    if raw["face_width"] < 0.15:
        warnings.append("You are too far from the camera. Move closer.")
        posture -= 10
    elif raw["face_width"] > 0.55:
        warnings.append("You are too close to the camera. Sit back a little.")
        posture -= 10
    if abs(raw["face_center_x"] - 0.5) > 0.2:
        warnings.append("Centre yourself in the frame.")
    if raw["face_top_y"] < 0.03:
        warnings.append("Lower the camera or move down so your whole head is visible.")
    if not raw["shoulders_visible"]:
        warnings.append("Show your shoulders so posture can be judged.")
    if eye < 60:
        warnings.append("Look at the camera lens to keep eye contact.")
    posture = _clamp(posture)
    if posture < 60:
        warnings.append("Sit up straight and keep your shoulders level.")
    if light_warning:
        warnings.append(light_warning)

    engagement = _clamp(0.45 * eye + 0.35 * posture + (20 if raw["smiling"] else 12))
    confidence = _clamp(0.5 * eye + 0.5 * posture)
    return {
        "face_detected": True,
        "eye_contact": eye,
        "posture": posture,
        "engagement": engagement,
        "emotion": raw["emotion"],
        "confidence": confidence,
        "brightness": round(brightness),
        "warnings": warnings,
    }


def summarize_frames(results):
    """Average per-frame scores into a video-level summary."""
    seen = [r for r in results if r["face_detected"]]
    if not seen:
        return {"frames_analyzed": len(results), "face_visible_percent": 0}
    avg = lambda k: int(round(sum(r[k] for r in seen) / len(seen)))
    emotions = {}
    for r in seen:
        emotions[r["emotion"]] = emotions.get(r["emotion"], 0) + 1
    warnings = {}
    for r in results:
        for w in r["warnings"]:
            warnings[w] = warnings.get(w, 0) + 1
    return {
        "frames_analyzed": len(results),
        "face_visible_percent": int(100 * len(seen) / len(results)),
        "eye_contact": avg("eye_contact"),
        "posture": avg("posture"),
        "engagement": avg("engagement"),
        "dominant_emotion": max(emotions, key=emotions.get),
        "recurring_warnings": [w for w, n in sorted(warnings.items(), key=lambda x: -x[1]) if n > 1],
        "backend": backend_name(),
    }
