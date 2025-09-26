"""Collect the Keras emotion weights into models/ and report what is missing.

The .h5 files are not committed (they are ~120 MB), so a fresh clone has to get
them from somewhere. Run this after cloning:

    uv run manodhvani-setup-models

Whisper, YAMNet and pyannote are not handled here — those libraries download
their own weights on first use (pyannote needs HF_TOKEN in .env).
"""

from __future__ import annotations

import shutil
import sys

from manodhvani.config import ROOT, settings

# filename -> (what loads it, how to regenerate it)
REQUIRED = {
    "ravdess_final_model.h5": (
        "manodhvani.pipeline.emotion.predict_from_array",
        "archive/notebooks/emotion-model-training.ipynb, RAVDESS section",
    ),
    "ravdess_cremad_focal_bilstm.h5": (
        "manodhvani.pipeline.emotion.predict_from_file",
        "archive/notebooks/emotion-model-training.ipynb, RAVDESS + CREMA-D section",
    ),
}

# Weights lived in the repository root before models/ existed. The trailing
# " (1)" is a browser download artefact from the original checkout.
LEGACY_NAMES = {
    "cnn_cremad_emotion_model (1).h5": "cnn_cremad_emotion_model.h5",
}


def main() -> int:
    models_dir = settings.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)

    for source_name, target_name in ({n: n for n in REQUIRED} | LEGACY_NAMES).items():
        source, target = ROOT / source_name, models_dir / target_name
        if source.exists() and not target.exists():
            shutil.move(str(source), str(target))
            print(f"moved   {source_name} -> {models_dir.name}/{target_name}")

    missing = [name for name in REQUIRED if not (models_dir / name).exists()]
    for name in REQUIRED:
        if name not in missing:
            print(f"present {models_dir.name}/{name}")

    if not missing:
        return 0

    print("\nMissing:")
    for name in missing:
        loaded_by, regenerate = REQUIRED[name]
        print(f"  {models_dir / name}")
        print(f"    loaded by:  {loaded_by}")
        print(f"    regenerate: {regenerate}")
    print(
        "\nEmotion analysis will report 'unknown' until these exist. Diarization,\n"
        "transcription, background events and urgency classification work without them."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
