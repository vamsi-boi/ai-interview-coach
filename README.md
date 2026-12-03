# 🎯 AI Interview Coach

![Python](https://img.shields.io/badge/python-3.9--3.12-blue.svg)
![Flask](https://img.shields.io/badge/flask-3.x-lightgrey.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

A web app for practising interview answers. Record yourself in the browser (or upload a video) and get:

- **Live feedback while recording**: eye contact, posture, expression and engagement scores, plus warnings, from face and pose tracking every 2 seconds.
- **A full report afterwards**: transcript, speaking pace, filler words and pauses from Faster-Whisper, body-language review of sampled frames, and content coaching from Google Gemini, including a STAR-method rewrite of your answer.
- **Fresh questions** generated for your role and difficulty level.

---

## ✨ Features

| Area | What it does |
|------|--------------|
| Question generator | Gemini writes a new question for the chosen role (Software Engineer, Data Analyst, ML Engineer, PM, Cybersecurity Analyst, …) and difficulty (Easy / Medium / Hard). A built-in question list is used if no API key is set. |
| Live recording | WebRTC camera capture, MediaRecorder recording (up to 2 minutes), frames sent to the server every 2 s for scoring; scores are smoothed over the last 3 frames. |
| Face and pose tracking | MediaPipe Face Mesh (iris position, head yaw and pitch, mouth shape) and Pose (shoulder tilt, lean). Falls back to OpenCV Haar cascades if MediaPipe is not available. |
| Speech analysis | Faster-Whisper transcription (GPU if available, else CPU), words per minute against a 120–160 WPM target, filler-word counts, pauses over 2 s, and a delivery score. |
| AI coaching | Gemini returns scores, strengths with examples, improvements with reasons and fixes, a STAR rewrite and at least 5 practice tips. A vision call reviews 6 sampled frames for eye contact, expression, posture, hands, lighting and background. |
| Works without a key | With no `GEMINI_API_KEY`, live tracking and speech metrics still work and the report gives rule-based delivery tips. |
| UI | Responsive glass-style layout with a light/dark toggle. |

---

## 🛠️ Tech Stack

- **Backend:** Python, Flask, FFmpeg
- **AI / ML:** Google Gemini (`google-genai` SDK, default model `gemini-2.5-flash`), Faster-Whisper, MediaPipe 0.10.14, OpenCV
- **Frontend:** HTML, CSS, vanilla JavaScript, WebRTC, MediaRecorder, Canvas API

---

## 📦 Installation

### Prerequisites
- Python **3.9–3.12** (MediaPipe 0.10.14 has no wheels for 3.13)
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH`
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey) (optional but recommended)
- An NVIDIA GPU speeds up transcription but is not required

### Setup

```bash
git clone https://github.com/vamsi-boi/ai-interview-coach.git
cd ai-interview-coach

python -m venv venv
# Windows:      venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env      # then put your GEMINI_API_KEY in .env
python app.py
```

Open <http://localhost:5000>. The first analysis downloads the Whisper model (about 150 MB for `base`).

To share a temporary public link for a demo, set `NGROK_TOKEN` in `.env`; the URL is printed when the app starts.

---

## 🚀 Usage

1. Pick a **role** and **difficulty**, then click **Generate New Question** (or type your own).
2. Either click **Turn on camera** → **Start Recording**, watching the live scores and warnings, or switch to **Upload Video**.
3. Click **Get Deep AI Analysis** and wait 20–60 seconds.
4. Read the report, then click **Back to Practice** and try again.

---

## 🔌 API

| Method | Endpoint | Body | Returns |
|--------|----------|------|---------|
| `GET` | `/api/health` | – | Whether Gemini, the face tracker and FFmpeg are available |
| `POST` | `/api/generate-question` | `{"role": "Data Analyst", "difficulty": "Hard"}` | `{"success": true, "question": "...", "source": "gemini"}` |
| `POST` | `/api/analyze-live-frame` | `{"frame": "data:image/jpeg;base64,..."}` | `{"success": true, "feedback": {"eye_contact": 78, "posture": 84, "engagement": 80, "emotion": "focused", "warnings": [...]}}` |
| `POST` | `/api/analyze` | multipart form: `video`, optional `question`, `role` | `{"success": true, "result": {"transcript_pack": {...}, "audio_coach": {...}, "video_coach": {...}}}` |

---

## 🏗️ How it works

```
Browser ──► /api/analyze
              │
              ├─ FFmpeg: re-encode to MP4 (max 120 s), extract 16 kHz mono WAV
              │
              ├─ Audio thread ─ Faster-Whisper transcript ─► WPM, fillers, pauses ─► Gemini content coaching
              │
              └─ Video thread ─ 3 clips × 2 frames ─► MediaPipe / OpenCV scores ─► Gemini vision coaching
                                                    (both threads run in parallel)
```

### Project structure

```
ai-interview-coach/
├── app.py               # Flask routes and the analysis pipeline
├── config.py            # Settings, read from environment variables
├── coach/
│   ├── media.py         # FFmpeg helpers: remux, audio and frame extraction
│   ├── speech.py        # Whisper transcription and delivery metrics
│   ├── vision.py        # Face and pose scoring for single frames
│   └── gemini.py        # Question generation and coaching prompts
├── templates/index.html
├── static/css/style.css
├── static/js/app.js     # Recording, live feedback and report rendering
├── tests/test_coach.py
├── requirements.txt
└── .env.example
```

---

## ⚙️ Configuration

All settings live in `config.py` and can be overridden in `.env`:

| Variable | Default | Purpose |
|----------|---------|---------|
| `GEMINI_API_KEY` | – | Enables AI questions and coaching |
| `GEMINI_TEXT_MODEL` / `GEMINI_VISION_MODEL` | `gemini-2.5-flash` | Gemini models used |
| `WHISPER_MODEL` | `base` | `tiny`, `base`, `small`, `medium` … (bigger is more accurate but slower) |
| `MAX_CONTENT_LENGTH` | `104857600` | Upload limit in bytes (100 MB) |
| `NGROK_TOKEN` | – | Optional public demo URL |
| `FLASK_DEBUG` | `0` | Set to `1` for development |

---

## 🧪 Tests

```bash
pip install pytest
pytest
```

The tests cover filler detection, pace and pause metrics, delivery scoring, clip sampling and frame decoding, and run without a GPU, API key or Whisper model.

---

## 🗺️ Roadmap

- [ ] Save sessions and show progress over time
- [ ] Export the report as PDF
- [ ] Timed practice sessions
- [ ] Answers in languages other than English

---

## 📝 License

MIT. See [LICENSE](LICENSE).

## 👤 Author

**Vamsi Krishna Patnaik** · [GitHub](https://github.com/vamsi-boi) · [LinkedIn](https://www.linkedin.com/in/vamsi-krishna-patnaik-1a626a31a/)
