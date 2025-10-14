# ManoDhvani — Emergency Call Analyzer

Turns a recording of an emergency call into a structured incident report. It separates the
speakers, transcribes what was said, estimates the emotional state of each speaker segment,
and asks a local LLM to assign an incident category, an urgency level and a summary. Reports
are stored in MongoDB and reviewed from a Next.js dashboard.

The motivation is triage: a dispatcher listening to a queue of recorded calls has no way to
tell which one is a cardiac arrest and which one is a noise complaint without playing both.
The pipeline gives every call a category and an urgency level before anyone opens it.

```bash
cp .env.example .env     # fill in HF_TOKEN
docker compose up --build
```

Dashboard on <http://localhost:3000>, API docs on <http://localhost:8000/docs>.

---

## What it does

Given a `.wav` (or any format ffmpeg reads):

1. **Speaker diarization** — pyannote `speaker-diarization-3.1` splits the audio into
   `(speaker, start, end)` segments.
2. **Transcription** — local Whisper transcribes the call, and each segment separately.
   Language is auto-detected rather than forced to English, so Hindi and Punjabi calls come
   back in their own script. Nothing is sent to a transcription API.
3. **Emotion per segment** — each diarized segment is cut out and run through a Keras
   CNN+BiLSTM trained on RAVDESS/CREMA-D. Segments longer than 10 s are split into 5 s
   sub-chunks and their probability vectors averaged, so a long turn does not collapse into
   one label.
4. **Urgency classification** — the transcript goes to Gemma 3 via Ollama, which returns
   JSON: `category`, `urgency`, `summary`, `details`.
5. **Storage** — the report, the source audio, and rendered waveform/spectrogram images are
   written to MongoDB (audio and images via GridFS).

```
audio ──► diarization ──┬─► per-segment transcript + emotion ─┐
                        │                                     ├─► Gemma 3 ──► category / urgency / summary
                        └─► whole-call transcript ────────────┘                        │
                                                                                       ▼
                                                    MongoDB (report + GridFS audio, plots)
                                                                                       │
                                          Next.js dashboard ◄──────────────────────────┘
```

Every stage degrades rather than aborting. A call that cannot be diarized is still
transcribed and classified; a missing emotion model does not lose the transcript. What failed
is recorded on the report under `warnings`, so a partial analysis is visibly partial rather
than looking like a confident empty result.

## Deploying the models separately

Every ML stage runs in the API process by default, and every one of them can be
moved behind an HTTP service without touching the pipeline. The pipeline talks
to `manodhvani.providers`, which resolves each stage to a backend at runtime:

```
                   TRANSCRIPTION_BACKEND=local          TRANSCRIPTION_BACKEND=manodhvani
                             │                                     │
   pipeline ──► providers ───┼──► Whisper in this process          └──► POST /v1/transcribe
                             │                                          on a Space, a container,
                             └──► ...                                   or anywhere else
```

| Stage | Backends | |
|---|---|---|
| `TRANSCRIPTION_BACKEND` | `local`, `manodhvani`, `hf-inference` | Whisper |
| `DIARIZATION_BACKEND` | `local`, `manodhvani` | pyannote |
| `EMOTION_BACKEND` | `local`, `manodhvani`, `hf-inference` | the two Keras models |
| `CLASSIFICATION_BACKEND` | `ollama`, `manodhvani`, `openai` | Gemma, or any OpenAI-compatible API |

Each takes `<STAGE>_URL`, `<STAGE>_TOKEN`, `<STAGE>_TIMEOUT` and
`<STAGE>_MAX_ATTEMPTS`. They are independent, so mixing is the normal case —
put diarization on a GPU Space, keep the rest in-process:

```bash
DIARIZATION_BACKEND=manodhvani
DIARIZATION_URL=https://you-manodhvani-diarization.hf.space
DIARIZATION_TOKEN=hf_...
```

The deployable services live in [`services/`](services/) — one directory per
model, each a FastAPI app with a Dockerfile and Hugging Face Space front matter,
ready to push. `GET /health/ready` reports which backend each stage is using.

To run the split topology locally, with containers standing in for Spaces:

```bash
docker compose -f docker-compose.yml -f docker-compose.services.yml \
               --profile services up --build
```

Remote calls retry with backoff on 5xx, because free-tier Spaces sleep and
answer 503 for up to a minute while they wake. A stage that stays unreachable
degrades the report rather than failing it, same as a missing model file.

---

There are two front ends over the same pipeline:

- **the FastAPI service** (`manodhvani.api`) — file uploads, live browser recording over a
  WebSocket, Twilio phone calls, and the report APIs the Next.js dashboard reads.
- **the Streamlit dashboard** (`manodhvani.dashboard`) — single-file analysis and inspection
  of intermediate output (waveform, spectrogram, per-segment emotion). This is where the
  YAMNet background-sound detector runs.

---

## Requirements

- Python 3.10.11 (pinned in `.python-version`; pyannote and the TensorFlow stack are the
  constraint)
- [uv](https://docs.astral.sh/uv/)
- MongoDB, local or Atlas
- [Ollama](https://ollama.com)
- ffmpeg on `PATH`
- A Hugging Face account, for the pyannote weights

Docker Compose provides MongoDB, Ollama and ffmpeg itself; only `HF_TOKEN` is yours to supply.

## Setup

### With Docker (recommended)

```bash
git clone https://github.com/V47VANSH/ManoDhvani.git
cd ManoDhvani
cp .env.example .env          # fill in HF_TOKEN
docker compose up --build
```

First start is slow: the API downloads Whisper and pyannote weights, and a one-shot job pulls
~3 GB of Gemma. Both land in named volumes, so it happens once.

The Keras emotion weights are **not** in the image — they are mounted from `./models`. See
[Models](#models) below. Without them the emotion stage reports `unknown` and everything else
still runs.

### Without Docker

```bash
uv sync
cp .env.example .env
```

`HF_TOKEN` is the only value you must fill in. Create a token at
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then open
[pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) and accept
the conditions on both — the download fails without that. Everything else in `.env.example`
has a working default. Per-machine overrides can go in `.env.local`, which is read after
`.env`.

```bash
ollama pull gemma3:4b
uv run manodhvani-setup-models     # puts the .h5 weights in models/
```

Run it:

```bash
uv run uvicorn manodhvani.api.app:app --reload --port 8000    # API
cd frontend-next && npm install && npm run dev                # dashboard, :3000
uv run streamlit run app.py                                   # per-segment inspection view
```

Upload a call from the dashboard, or straight to the API:

```bash
curl -F "file=@call.wav" http://localhost:8000/upload-audio
```

Processing takes roughly 1–3 minutes for a few minutes of audio on CPU; diarization
dominates. It is much faster with CUDA — both the diarization pipeline and Whisper move to
the GPU automatically when `torch.cuda.is_available()`.

### Phone calls (optional)

Skip this unless you want Twilio to route real calls into the pipeline. Twilio connects to
the media stream from its own network, so the API has to be reachable from the internet:

```bash
ngrok http 8000
```

Put the https URL it prints in `PUBLIC_BASE_URL`, then point your Twilio number's voice
webhook at `<that URL>/webhook/voice`. Without `PUBLIC_BASE_URL` the webhook returns 503
rather than answering with TwiML it knows cannot connect — a call that connects and then
silently drops its audio is worse than one that is refused.

---

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/upload-audio` | Upload a recording, run the full pipeline, return the stored report |
| `GET` | `/api/call-reports` | All reports, summary fields only |
| `GET` | `/api/call-reports/urgent` | Reports whose urgency is `critical` or `high` |
| `GET` | `/api/call-reports/pending` | Reports not yet marked attended |
| `GET` | `/api/call-reports/sorted` | Triage order: unattended, then most urgent, then newest |
| `GET` | `/api/call-reports/{call_sid}` | One report, summary fields |
| `GET` | `/api/call-reports/{call_sid}/full` | One report, with audio and plots as base64 |
| `POST` | `/api/call-reports/{call_sid}/attend` | Claim a call (`?attended_by=`) |
| `GET` | `/api/live-calls` | Calls currently in progress |
| `GET` | `/api/live-calls/{call_sid}` | State of one in-progress call |
| `WS` | `/ws/live-recording` | Browser microphone stream, transcribed and classified per chunk |
| `WS` | `/ws/live-calls` | Push updates for in-progress calls to the dashboard |
| `WS` | `/websocket/call/{call_sid}` | Twilio Media Stream audio for one call |
| `POST` | `/webhook/voice` | Twilio incoming-call webhook; answers with TwiML that forks the audio |
| `GET` | `/health` | Liveness |
| `GET` | `/health/ready` | Readiness, with a per-dependency breakdown |

A stored report:

```json
{
  "call_sid": "upload-call-20250925T141203",
  "name": "call.wav",
  "timestamp": "2025-09-25T14:12:03.914Z",
  "from_no": null,
  "transcript": "there's been an accident on the highway, someone is not breathing",
  "segments": [
    {
      "speaker": "SPEAKER_00", "start": 0.0, "end": 4.2,
      "transcript": "there's been an accident on the highway",
      "emotion": "fear", "confidence": 0.81
    }
  ],
  "emotion": "fear",
  "emotion_confidence": 0.78,
  "emotion_probs": { "fear": 0.78, "sad": 0.09, "neutral": 0.05 },
  "events": [],
  "category": "medical_emergency",
  "urgency": "critical",
  "summary": "Caller reports a highway collision with an unresponsive victim.",
  "details": { "location": "", "caller_name": "", "injured_count": "1", "extra": "" },
  "status": "pending",
  "attended_by": null,
  "warnings": [],
  "audio": "6856a9aa54f06190bb70978b",
  "waveform": "6856a9aa54f06190bb70978d",
  "spectrogram": "6856a9aa54f06190bb70978f"
}
```

`audio`, `waveform` and `spectrogram` are GridFS ids; `/api/call-reports/{call_sid}/full`
resolves them into a `media` object as base64. PDF export is done client-side with jsPDF.

Documents written before 0.3 used different keys (`"Major emotion"`, `"summery"`, a nested
`audio_data` list). They are upgraded on read by `normalise_report`, so an existing
collection keeps working without a migration.

---

## Layout

| Path | |
|------|---|
| `src/manodhvani/config.py` | All environment variables, model names and paths |
| `src/manodhvani/pipeline/` | One module per stage: `diarization`, `transcription`, `emotion`, `classification`, `visualisation` |
| `src/manodhvani/pipeline/batch.py` | Completed recording → stored report |
| `src/manodhvani/pipeline/live.py` | One chunk of an in-progress call |
| `src/manodhvani/providers/` | Backend selection: one local and one HTTP implementation per stage |
| `src/manodhvani/storage/` | Report schema and MongoDB/GridFS access |
| `src/manodhvani/api/` | FastAPI app, routes, serialisation, live-call state |
| `src/manodhvani/dashboard/` | Streamlit app and its analysis components |
| `src/manodhvani/nlp/` | Bilingual keyword lexicon and the non-LLM urgency heuristic |
| `src/manodhvani/utils/` | ffmpeg bootstrap, audio conversion |
| `frontend-next/` | Next.js 15 dashboard |
| `tests/` | Unit tests; no MongoDB, Ollama or weights needed |
| `services/` | The models as standalone deployments (Hugging Face Spaces, containers) |
| `docker/` | API and frontend images |
| `archive/` | Earlier experiments, prototypes and training notebooks — nothing imports these |

`main.py` and `app.py` at the root are thin entry points, so `uvicorn main:app` and
`streamlit run app.py` keep working.

## Models

| Stage | Model |
|-------|-------|
| Diarization | `pyannote/speaker-diarization-3.1`, with embedding-based post-clustering in the dashboard to merge over-segmented speakers |
| Transcription | Whisper, run locally, size set by `WHISPER_MODEL` (default `base`; `large-v3` is what the Hindi/Punjabi work used) |
| Emotion | CNN+BiLSTM on 130×120 MFCCs. `ravdess_final_model.h5` predicts 8 classes; `ravdess_cremad_focal_bilstm.h5` is the later 6-class model trained with focal loss on RAVDESS + CREMA-D. Both are normalised to one label vocabulary |
| Background sounds | YAMNet from TF Hub, mapped through `yamnet_class_map.csv` |
| Classification | Gemma 3 4B via Ollama, prompted for strict JSON |

The `.h5` files are not in the repository (~120 MB). `uv run manodhvani-setup-models` reports
what is missing and where it came from; `archive/notebooks/emotion-model-training.ipynb`
regenerates them from RAVDESS and CREMA-D.

## Development

```bash
uv sync                  # includes the dev group
uv run pytest            # 174 tests, no external services
uv run ruff check src tests
uv run ruff format src tests
```

Tests marked `integration` need MongoDB, Ollama or the model weights and are deselected by
default; run them with `uv run pytest -m integration`.

CI runs the backend lint and tests, the frontend lint/typecheck/build, and builds both
Docker images on every push and pull request.

## Known gaps

- Background-sound detection is wired into the Streamlit app only. The batch pipeline stores
  an empty `events` list, so YAMNet output does not reach the LLM prompt or the stored report.
- `/upload-audio` is synchronous. The pipeline runs in a worker thread so it no longer blocks
  the event loop or the live-call WebSockets, but the HTTP request is still held open for the
  one to three minutes an analysis takes. A job queue is the honest fix, and would also let a
  restart resume work instead of losing it.
- Live-call state is in-process. Running more than one API replica would need it in Redis;
  the finished reports are in MongoDB either way.
- Moving a stage to a remote backend adds a network round trip per call to it. That is
  noise next to a multi-minute batch analysis and is not noise in the live path, where a
  chunk arrives every ten seconds — keep live-path stages local or nearby.
- The services duplicate the feature extraction rather than importing it, because a Space
  is its own repository. `tests/test_service_contract.py` asserts the constants match, so a
  drift fails CI rather than silently returning different answers.
- Diarization is the slowest stage by a wide margin, and the two emotion models disagree
  about how many classes there are (8 vs 6) — the labels are reconciled, but a segment scored
  by one model is not directly comparable to a whole call scored by the other.
- The keyword heuristic in `nlp/` handles adjacent negation and prefers the more specific of
  two overlapping terms, but it is a lexicon, not a parser. It is a fallback and a sanity
  check, not a classifier.
- There is no alerting. Reports land in MongoDB and wait for someone to open the dashboard;
  an urgent call does not page anybody.
- There is no authentication on the API. It is designed to sit behind something that has it.
