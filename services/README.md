# Model services

Each ML stage of the pipeline can run in the API process or as its own
deployment. These are the deployments. They are plain FastAPI apps with a
Dockerfile, ready to push to a Hugging Face Space, a container host, or
anything else that runs a container.

| Service | Model | Why you would move it out |
|---|---|---|
| [`transcription/`](transcription/) | Whisper | Biggest dependency (torch). Wants a GPU for `large-v3`. |
| [`diarization/`](diarization/) | pyannote 3.1 | Slowest stage by a wide margin; the clearest GPU win. |
| [`emotion/`](emotion/) | Two Keras CNN+BiLSTMs | Pulls in all of TensorFlow for two small models. |

Classification (Gemma) is not here: it already speaks HTTP. Point
`OLLAMA_HOST` at another machine, or set `CLASSIFICATION_BACKEND=openai` and
use any OpenAI-compatible endpoint.

## Why they duplicate code

A Hugging Face Space is its own git repository. A service that imported
`manodhvani.pipeline` could not be pushed to one without dragging the whole
package and its dependencies along, which defeats the point of moving the model
out. Each service is therefore self-contained, and the feature extraction is
duplicated rather than shared.

That duplication is load-bearing and has to stay in step: the emotion service's
MFCC parameters and label order must match `manodhvani/pipeline/emotion.py`, or
the same audio gets different answers depending on where the model ran.
`tests/test_service_contract.py` asserts the constants match.

## The contract

Every service:

- listens on `PORT` (default `7860`, which is what Spaces expect)
- answers `GET /health` without loading a model
- loads its model on first request, not at import — a Space that loads during
  startup fails its healthcheck while it downloads
- takes audio as multipart `audio=<file>` on a `POST /v1/<stage>`
- returns JSON, and an error as `{"detail": "..."}` with a 4xx/5xx status
- honours `SERVICE_TOKEN`: when set, callers must send
  `Authorization: Bearer <token>`

| Stage | Request | Response |
|---|---|---|
| `POST /v1/transcribe` | `audio`, optional `language` | `{"text", "language", "duration"}` |
| `POST /v1/diarize` | `audio`, optional `min_duration` | `{"segments": [{"speaker", "start", "end"}], "speakers", "duration"}` |
| `POST /v1/emotion?scope=call\|segment` | `audio` | `{"label", "confidence", "probabilities", "model"}` |

The client sends 16 kHz mono WAV regardless of what was uploaded, so a service
never has to guess the format it was handed.

## Pointing the API at them

Per stage, in `.env`:

```bash
TRANSCRIPTION_BACKEND=manodhvani
TRANSCRIPTION_URL=https://you-manodhvani-transcription.hf.space
TRANSCRIPTION_TOKEN=...          # if the service sets SERVICE_TOKEN
TRANSCRIPTION_TIMEOUT=120        # seconds
TRANSCRIPTION_MAX_ATTEMPTS=3
```

Same shape for `DIARIZATION_*`, `EMOTION_*`, `CLASSIFICATION_*`. Each defaults
to `local`, so mixing is the normal case — run diarization on a GPU Space and
keep the rest in-process, or move everything out and run an API container with
no ML dependencies at all.

`GET /health/ready` on the main API reports which backend each stage is using.

## Deploying to a Hugging Face Space

Each directory is the whole Space. The `README.md` front matter (`sdk: docker`,
`app_port: 7860`) is what tells Spaces how to build it.

```bash
huggingface-cli repo create manodhvani-transcription --type space --space_sdk docker
git clone https://huggingface.co/spaces/<you>/manodhvani-transcription
cp services/transcription/* manodhvani-transcription/
cd manodhvani-transcription && git add . && git commit -m "Deploy" && git push
```

Set secrets in the Space settings, not in the repository: `HF_TOKEN` for
diarization, `SERVICE_TOKEN` for any service you do not want world-readable.

**Free-tier Spaces sleep** after inactivity and return 503 for up to a minute
while they wake. The client treats 503 as retryable with backoff for exactly
this reason, but the first request after a quiet period will still be slow. For
anything where that matters, use a paid Space or an Inference Endpoint.

## Running them locally

```bash
docker compose --profile services up
```

That brings up all three alongside the API with the environment already pointed
at them — the same wiring as a remote deployment, without the network. Useful
for checking the contract before you push a Space.

Or one at a time:

```bash
cd services/transcription
pip install -r requirements.txt
python app.py        # http://localhost:7860/docs
```
