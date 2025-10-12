---
title: ManoDhvani Transcription
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ManoDhvani — transcription

Whisper behind an HTTP endpoint. Language is auto-detected, so Hindi and
Punjabi calls come back in their own script.

## Endpoints

`POST /v1/transcribe` — multipart, `audio=<file>`, optional `language=<iso>`

```json
{ "text": "there has been an accident", "language": "en", "duration": 4.1 }
```

`GET /health` — `{"status": "ok", "model": "base", "device": "cpu", "loaded": true}`

## Configuration

| Variable | Default | |
|---|---|---|
| `WHISPER_MODEL` | `base` | `tiny`/`base`/`small`/`medium`/`large-v3` |
| `SERVICE_TOKEN` | unset | When set, callers must send `Authorization: Bearer <token>` |
| `MAX_UPLOAD_MB` | `100` | Larger uploads get 413 |
| `PRELOAD_MODEL` | unset | Load at startup instead of on first request |
| `LOG_LEVEL` | `INFO` | |

On the free CPU tier, `base` is the largest size that answers in reasonable
time. `large-v3` needs a GPU Space.

## Use it from ManoDhvani

```bash
TRANSCRIPTION_BACKEND=manodhvani
TRANSCRIPTION_URL=https://<you>-manodhvani-transcription.hf.space
TRANSCRIPTION_TOKEN=<SERVICE_TOKEN, if you set one>
```

A Space with no `SERVICE_TOKEN` is world-readable. Fine for a demo; set one
before sending real call audio through it.
