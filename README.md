# ManoDhvani — Emergency Call Analyzer

Turns a recording of an emergency call into a structured incident report. It separates the
speakers, transcribes what was said, estimates the emotional state of each speaker segment,
and asks a local LLM to assign an incident category, an urgency level and a summary. Reports
are stored in MongoDB and reviewed from a Next.js dashboard.

The motivation is triage: a dispatcher listening to a queue of recorded calls has no way to
tell which one is a cardiac arrest and which one is a noise complaint without playing both.
The pipeline gives every call a category and an urgency level before anyone opens it.

---

## What it does

Given a `.wav` (or any format ffmpeg reads):

1. **Speaker diarization** — pyannote `speaker-diarization-3.1` splits the audio into
   `(speaker, start, end)` segments.
2. **Transcription** — local Whisper transcribes the full call. Language is
   auto-detected rather than forced to English, so Hindi and Punjabi calls come
   back in their own script. Nothing is sent to a transcription API.
3. **Emotion per segment** — each diarized segment is cut out and run through a Keras
   CNN+BiLSTM trained on RAVDESS/CREMA-D. Segments longer than 10 s are split into 5 s
   sub-chunks so a long turn does not collapse into one label.
4. **Urgency classification** — the transcript, the emotion track and the speaker layout go
   to Gemma 3 via Ollama, which returns JSON: `category`, `urgency`, `summary`.
5. **Storage** — the report, the source audio, and rendered waveform/spectrogram images are
   written to MongoDB (audio and images via GridFS).

```
audio ──► diarization ──┬─► per-segment emotion ──┐
                        │                         ├─► Gemma 3 ──► category / urgency / summary
                        └─► Whisper transcript ───┘                        │
                                                                           ▼
                                                    MongoDB (report + GridFS audio, plots)
                                                                           │
                                          Next.js dashboard ◄──────────────┘
```

There are two front ends over the same pipeline:

- **`main.py`** — the FastAPI service. Handles file uploads, live browser recording over a
  WebSocket, Twilio phone calls, and the report APIs the Next.js dashboard reads.
- **`app.py`** — a Streamlit dashboard used for single-file analysis and for inspecting
  intermediate output (waveform, spectrogram, per-segment emotion). This is where the
  YAMNet background-sound detector runs.

Both share one Whisper model, loaded on first use and sized by `WHISPER_MODEL`.

---

## Requirements

- Python 3.10.11 (pinned in `.python-version`; pyannote and the TensorFlow stack are the
  constraint)
- [uv](https://docs.astral.sh/uv/)
- MongoDB, local or Atlas
- [Ollama](https://ollama.com)
- ffmpeg — `utils/setup_ffmpeg.py` downloads a local copy if it is not on `PATH`
- A Hugging Face account, for the pyannote weights

## Setup

```bash
git clone https://github.com/V47VANSH/ManoDhvani.git
cd ManoDhvani
uv sync
```

Configure the environment:

```bash
cp .env.example .env
```

`HF_TOKEN` is the only value you must fill in. Create a token at
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then open
[pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) and accept
the conditions on both — the download fails silently-ish without that. Everything else in
`.env.example` has a working default; `MONGO_URI` only needs changing if Mongo is not on
`localhost:27017`. Per-machine overrides can go in `.env.local`, which is read after `.env`.

Pull the LLM:

```bash
ollama pull gemma3:4b
```

Put the emotion weights in place:

```bash
uv run python scripts/setup_models.py
```

The `.h5` files are not in the repository. If you do not have them, the script prints where
they came from — `archive/notebooks/emotion-model-training.ipynb` regenerates them from
RAVDESS and CREMA-D. Everything except the emotion stage runs without them.

### Phone calls (optional)

Skip this unless you want Twilio to route real calls into the pipeline. Twilio
connects to the media stream from its own network, so the API has to be reachable
from the internet:

```bash
ngrok http 8000
```

Put the https URL it prints in `PUBLIC_BASE_URL`, then point your Twilio number's
voice webhook at `<that URL>/webhook/voice`. Without `PUBLIC_BASE_URL` the webhook
refuses to answer with TwiML it knows cannot connect.

## Running

Backend:

```bash
uv run uvicorn main:app --reload --port 8000
```

Frontend:

```bash
cd frontend-next
npm install
npm run dev              # http://localhost:3000
```

Streamlit dashboard, if you want the per-segment view:

```bash
uv run streamlit run app.py
```

Upload a call from the dashboard, or straight to the API:

```bash
curl -F "file=@call.wav" http://localhost:8000/upload-audio
```

Processing takes roughly 1–3 minutes for a few minutes of audio on CPU; diarization
dominates. It is much faster with CUDA — both the diarization pipeline and Whisper move to
the GPU automatically when `torch.cuda.is_available()`.

---

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/upload-audio` | Upload a recording, run the full pipeline, return the stored report |
| `GET` | `/api/call-reports` | All reports, summary fields only |
| `GET` | `/api/call-reports/urgent` | Reports whose urgency is exactly `urgent` |
| `GET` | `/api/call-reports/pending` | Reports not yet marked attended |
| `GET` | `/api/call-reports/sorted` | Reports ordered by urgency, then recency |
| `GET` | `/api/call-reports/{call_sid}/full` | One report, including audio and plot images as base64 |
| `GET` | `/api/live-calls` | Calls currently in progress |
| `GET` | `/api/live-calls/{call_sid}` | State of one in-progress call |
| `WS` | `/ws/live-recording` | Browser microphone stream, transcribed and classified per chunk |
| `WS` | `/ws/live-calls` | Push updates for in-progress calls to the dashboard |
| `WS` | `/websocket/call/{call_sid}` | Twilio Media Stream audio for one call |
| `POST` | `/webhook/voice` | Twilio incoming-call webhook; answers with TwiML that forks the audio to the media-stream socket |
| `GET` | `/health` | Liveness check |

A stored report looks like:

```json
{
  "call_sid": "UploadedAudio-call.wav-2025-07-19 22:14:03",
  "timestamp": "2025-07-19 22:14:03",
  "transcript": "there's been an accident on the highway, someone is not breathing",
  "audio_data": [{ "SPEAKER_00": { "emotion": "fear", "confidence": 0.81, "start": 0.0, "end": 4.2 } }],
  "Major emotion": "fear",
  "emotion_probs": { "fear": 0.81, "sad": 0.09, "neutral": 0.05 },
  "category": "medical",
  "urgency": "critical",
  "summery": "Caller reports a highway collision with an unresponsive victim.",
  "status": "pending",
  "attended_by": null,
  "audio": "6856a9aa54f06190bb70978b",
  "waveform": "6856a9aa54f06190bb70978d",
  "spectrogram": "6856a9aa54f06190bb70978f"
}
```

`audio`, `waveform` and `spectrogram` are GridFS ids; `/api/call-reports/{call_sid}/full`
resolves them to base64. PDF export is done client-side in the dashboard with jsPDF.

---

## Layout

| Path | |
|------|---|
| `main.py` | FastAPI service: uploads, Twilio, live WebSockets, report APIs |
| `app.py` | Streamlit analysis dashboard |
| `config.py` | All environment variables, model names and paths |
| `Final_audio_worker.py` | Batch pipeline for a completed recording; writes the report |
| `Liveworker.py` | Per-chunk pipeline for live audio |
| `diarization.py` | pyannote wrapper used by the batch pipeline |
| `whisper_transcriber.py` | Whisper wrapper and audio→array conversion |
| `emotion_classipfication.py`, `test_final.py` | The two Keras emotion models |
| `lang.py` | Gemma prompt and JSON parsing for category/urgency/summary |
| `components/` | Streamlit-side units: emotion, diarization, YAMNet background sounds, urgency |
| `utils/` | ffmpeg bootstrap, audio slicing |
| `NLP/`, `keywords/` | Transcript analysis and the emergency keyword lexicon |
| `scripts/setup_models.py` | Puts the `.h5` weights in `models/` |
| `frontend-next/` | Next.js 14 dashboard |
| `archive/` | Earlier experiments, prototypes and training notebooks — nothing imports these |

## Models

| Stage | Model |
|-------|-------|
| Diarization | `pyannote/speaker-diarization-3.1`, with embedding-based post-clustering in `components/speaker_diarization.py` to merge over-segmented speakers |
| Transcription | Whisper, run locally, size set by `WHISPER_MODEL` (default `base`; `large-v3` is what the Hindi/Punjabi work used) |
| Emotion | CNN+BiLSTM on 130×120 MFCCs. `ravdess_final_model.h5` predicts 8 classes (angry, disgust, fear, happy, neutral, sad, surprise, calm); `ravdess_cremad_focal_bilstm.h5` is the later 6-class model trained with focal loss on RAVDESS + CREMA-D |
| Background sounds | YAMNet from TF Hub, mapped through `components/yamnet_class_map.csv` |
| Classification | Gemma 3 4B via Ollama, prompted for strict JSON |

## Known gaps

- Background-sound detection is wired into the Streamlit app only. `new_worker()` in
  `Final_audio_worker.py` still writes a placeholder `events` field, so YAMNet output does
  not reach the LLM prompt or the stored report.
- Diarization is the slowest stage by a wide margin and runs synchronously inside the upload
  request, so a large file will hold the connection open.
- Emotion labels differ between the two `.h5` models (8 classes vs 6), and which one is used
  depends on the code path.
- The two workers write two different report schemas into the same collection:
  `process_Completed_audio_file()` stores a single `confidence`, `new_worker()` stores
  per-segment `audio_data` and `events`. That is why reading a report needs so many
  defensive `.get()` calls, and why `/api/call-reports/urgent` matches the literal
  string `urgent` — the urgency vocabulary is whatever the LLM returned that run.
- The transcript is stored once for the whole call rather than per speaker segment.
- There is no alerting. Reports land in MongoDB and wait for someone to open the
  dashboard; an urgent call does not page anybody.
- `/upload-audio` is synchronous. A job queue would be the honest fix for both this
  and the diarization blocking above.
