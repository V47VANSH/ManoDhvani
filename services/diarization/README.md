---
title: ManoDhvani Diarization
emoji: 🗣️
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# ManoDhvani — speaker diarization

pyannote `speaker-diarization-3.1` behind an HTTP endpoint. This is the slowest
stage of the pipeline and the one that most benefits from a GPU, which is the
main reason to run it separately.

## Endpoints

`POST /v1/diarize` — multipart, `audio=<file>`, optional `min_duration=<seconds>`

```json
{
  "segments": [{ "speaker": "SPEAKER_00", "start": 0.0, "end": 4.2 }],
  "speakers": 2,
  "duration": 31.7
}
```

`GET /health` — also reports whether a token is configured.

## Configuration

| Variable | Default | |
|---|---|---|
| `HF_TOKEN` | **required** | Set it as a Space **Secret**, not a Variable |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-3.1` | |
| `SERVICE_TOKEN` | unset | Bearer token callers must present |
| `MAX_UPLOAD_MB` | `100` | |
| `PRELOAD_MODEL` | unset | Load at startup instead of on first request |

`HF_TOKEN` must belong to an account that has accepted the terms on **both**
[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
Without that, pyannote returns no pipeline and `/v1/diarize` answers 503 saying
so.

## Use it from ManoDhvani

```bash
DIARIZATION_BACKEND=manodhvani
DIARIZATION_URL=https://<you>-manodhvani-diarization.hf.space
DIARIZATION_TOKEN=<SERVICE_TOKEN, if you set one>
DIARIZATION_TIMEOUT=300
```
