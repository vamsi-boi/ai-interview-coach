"""Google Gemini calls: question generation and coaching reports."""
import json
import random
import re

_client = None

FALLBACK_QUESTIONS = {
    "Easy": [
        "Tell me about yourself and why you are interested in this {role} role.",
        "What is one project you are proud of, and what was your part in it?",
        "How do you keep your skills up to date as a {role}?",
    ],
    "Medium": [
        "Describe a time you had to learn a new tool quickly to finish a task. What did you do?",
        "Tell me about a disagreement with a teammate and how you resolved it.",
        "Walk me through how you would approach your first month as a {role} here.",
    ],
    "Hard": [
        "Describe a project that failed or went off track. What did you change afterwards?",
        "Tell me about a time you had to make a decision with incomplete information.",
        "As a {role}, how would you handle two urgent priorities from different stakeholders?",
    ],
}

QUESTION_ANGLES = [
    "a past conflict", "a technical trade-off", "a failure and its lesson", "leadership without authority",
    "working under a deadline", "learning something new fast", "handling ambiguity", "measuring impact",
    "receiving tough feedback", "improving a process", "a mistake you caught", "explaining something complex",
]


class GeminiUnavailable(RuntimeError):
    """Raised when no API key is set or the SDK is missing."""


def _get_client(api_key):
    global _client
    if not api_key:
        raise GeminiUnavailable("GEMINI_API_KEY is not set")
    if _client is None:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise GeminiUnavailable("google-genai is not installed") from exc
        _client = genai.Client(api_key=api_key)
    return _client


def _parse_json(text):
    """Parse JSON from a model reply, tolerating ```json fences."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


def _generate(api_key, model, parts, temperature=0.4, as_json=True):
    from google.genai import types

    client = _get_client(api_key)
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json" if as_json else "text/plain",
    )
    resp = client.models.generate_content(model=model, contents=parts, config=cfg)
    return _parse_json(resp.text) if as_json else resp.text.strip()


# --------------------------------------------------------------------------- Questions

def generate_question(api_key, model, role, difficulty):
    """Return (question, source) where source is 'gemini' or 'fallback'."""
    angle = random.choice(QUESTION_ANGLES)
    prompt = (
        f"You are an experienced interviewer hiring a {role}. Write ONE {difficulty.lower()} "
        f"interview question focused on {angle}. Make it specific to the role, answerable in "
        "1-2 minutes, and different from common textbook questions. "
        'Reply as JSON: {"question": "..."}'
    )
    try:
        data = _generate(api_key, model, [prompt], temperature=1.0)
        question = str(data.get("question", "")).strip()
        if question:
            return question, "gemini"
    except Exception:
        pass
    pool = FALLBACK_QUESTIONS.get(difficulty, FALLBACK_QUESTIONS["Medium"])
    return random.choice(pool).format(role=role), "fallback"


# --------------------------------------------------------------------------- Coaching

AUDIO_PROMPT = """You are an expert interview coach. Evaluate the candidate's spoken answer.

Interview question: {question}
Role: {role}

Transcript:
\"\"\"{transcript}\"\"\"

Measured delivery metrics (trust these numbers): {metrics}

Reply as JSON with exactly these keys:
{{
  "overall_score": <0-100>,
  "content_score": <0-100>,
  "delivery_score": <0-100>,
  "confidence_level": "low" | "medium" | "high",
  "summary": "<2 sentences>",
  "strengths": [{{"point": "...", "example": "<quote or detail from the answer>"}}],
  "improvements": [{{"issue": "...", "why_it_matters": "...", "fix": "..."}}],
  "rewritten_answer": "<the answer rewritten with the STAR method, first person, under 180 words>",
  "tips": [{{"tip": "...", "how_to_practice": "..."}}]
}}
Give 2-4 strengths, 2-4 improvements and at least 5 tips. Be specific to this answer."""

VIDEO_PROMPT = """You are an expert interview coach reviewing still frames from a candidate's
video answer. Measured scores from face and pose tracking: {summary}

Judge eye contact, facial expression, posture, hand position, shoulder tension, background,
lighting and camera framing. Reply as JSON with exactly these keys:
{{
  "body_language_score": <0-100>,
  "eye_contact": {{"assessment": "...", "steps": ["..."]}},
  "expression": {{"assessment": "...", "steps": ["..."]}},
  "posture": {{"assessment": "...", "steps": ["..."]}},
  "hands_and_shoulders": {{"assessment": "...", "steps": ["..."]}},
  "environment": {{"assessment": "...", "steps": ["..."]}},
  "top_priority": "<the single most important change>"
}}"""


def audio_coach(api_key, model, question, role, transcript, metrics):
    _get_client(api_key)
    if not transcript:
        return {"available": False, "reason": "No speech was detected in the recording."}
    prompt = AUDIO_PROMPT.format(
        question=question or "(not provided)", role=role or "(not provided)",
        transcript=transcript[:6000], metrics=json.dumps(metrics),
    )
    data = _generate(api_key, model, [prompt])
    data["available"] = True
    return data


def video_coach(api_key, model, frame_paths, summary):
    _get_client(api_key)  # raises GeminiUnavailable before touching the SDK
    from google.genai import types

    if not frame_paths:
        return {"available": False, "reason": "No frames could be extracted from the video."}
    parts = [VIDEO_PROMPT.format(summary=json.dumps(summary))]
    for path in frame_paths[:6]:
        with open(path, "rb") as fh:
            parts.append(types.Part.from_bytes(data=fh.read(), mime_type="image/jpeg"))
    data = _generate(api_key, model, parts)
    data["available"] = True
    return data


# --------------------------------------------------------------------------- Offline fallback

def rule_based_audio_coach(metrics, delivery):
    """Basic coaching from metrics alone, used when Gemini is not configured."""
    tips = []
    low, high = metrics["ideal_wpm_range"]
    if metrics["pace_verdict"] == "too fast":
        tips.append({"tip": f"Slow down to {low}-{high} words per minute.",
                     "how_to_practice": "Pause for one breath after every key point."})
    elif metrics["pace_verdict"] == "too slow":
        tips.append({"tip": f"Speed up slightly to {low}-{high} words per minute.",
                     "how_to_practice": "Rehearse your answer outline so you know what comes next."})
    if metrics["filler_total"]:
        top = max(metrics["fillers"], key=metrics["fillers"].get)
        tips.append({"tip": f'Cut filler words, especially "{top}".',
                     "how_to_practice": "Replace fillers with a short silent pause."})
    if metrics["long_pauses"]:
        tips.append({"tip": "Reduce long pauses mid-answer.",
                     "how_to_practice": "Structure answers with STAR: Situation, Task, Action, Result."})
    tips.append({"tip": "End every answer with a measurable result.",
                 "how_to_practice": "Add one number (time saved, accuracy, users) to each story."})
    return {
        "available": True,
        "source": "rule-based",
        "overall_score": delivery,
        "delivery_score": delivery,
        "summary": "Set GEMINI_API_KEY for full AI coaching on answer content. "
                   "This report covers delivery only.",
        "strengths": [],
        "improvements": [],
        "tips": tips,
    }
