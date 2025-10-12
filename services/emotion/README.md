---
title: ManoDhvani Emotion
emoji: 😟
colorFrom: red
colorTo: orange
sdk: docker
app_port: 7860
pinned: false
---

# ManoDhvani — speech emotion recognition

Hosts both trained CNN+BiLSTM models and picks between them per request.

| `scope` | Weights | |
|---|---|---|
| `call` | `ravdess_cremad_focal_bilstm.h5` | 6 classes, focal loss, RAVDESS + CREMA-D. Reads a fixed 3-second window. |
| `segment` | `ravdess_final_model.h5` | 8 classes, RAVDESS. Takes the whole waveform. |

The two were trained with different label sets (`fearful` vs `fear`); both are
normalised to one vocabulary before the response leaves, so a caller never has
to know which model answered.

## Endpoints

`POST /v1/emotion?scope=call|segment` — multipart, `audio=<file>`

```json
{
  "label": "fear",
  "confidence": 0.81,
  "probabilities": { "fear": 0.81, "sad": 0.09, "neutral": 0.05 },
  "model": "ravdess_cremad_focal_bilstm.h5"
}
```

## Weights

Not in this repository — they are ~120 MB. Either:

- mount them at `MODELS_DIR` (default `models/`), or
- set `HF_MODEL_REPO` to a Hugging Face **model** repo holding both `.h5`
  files, and they are downloaded on first use.

On a Space, the second is the practical option:

```bash
huggingface-cli repo create manodhvani-emotion --type model
huggingface-cli upload <you>/manodhvani-emotion models/ravdess_final_model.h5
huggingface-cli upload <you>/manodhvani-emotion models/ravdess_cremad_focal_bilstm.h5
```

then set `HF_MODEL_REPO=<you>/manodhvani-emotion` (and `HF_TOKEN` if private).

Without weights, `/v1/emotion` answers 503 and the main pipeline records the
emotion as `unknown` rather than guessing — every other stage still runs.

## Configuration

| Variable | Default | |
|---|---|---|
| `MODELS_DIR` | `models` | Where to look for the `.h5` files |
| `HF_MODEL_REPO` | unset | Hugging Face model repo to fetch them from |
| `HF_TOKEN` | unset | Needed only if that repo is private |
| `SERVICE_TOKEN` | unset | Bearer token callers must present |
| `MAX_UPLOAD_MB` | `100` | |

## Use it from ManoDhvani

```bash
EMOTION_BACKEND=manodhvani
EMOTION_URL=https://<you>-manodhvani-emotion.hf.space
EMOTION_TOKEN=<SERVICE_TOKEN, if you set one>
```
