"""Collect the Keras emotion weights into models/ and report what is missing.

The .h5 files are no longer committed (they were ~120 MB), so a fresh clone has
to get them from somewhere. Run this after cloning:

    python scripts/setup_models.py

Whisper, YAMNet and pyannote are not handled here — those libraries download
their own weights on first use (pyannote needs HF_TOKEN in .env).
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# filename -> (what loads it, how to regenerate it)
REQUIRED = {
    "ravdess_final_model.h5": (
        "emotion_classipfication.py, components/emotion_classifier.py",
        "archive/notebooks/emotion-model-training.ipynb, RAVDESS section",
    ),
    "ravdess_cremad_focal_bilstm.h5": (
        "test_final.py",
        "archive/notebooks/emotion-model-training.ipynb, RAVDESS + CREMA-D section",
    ),
}

# Weights lived in the repo root before models/ existed. The trailing " (1)" is
# a browser download artefact from the original checkout.
LEGACY_NAMES = {
    "cnn_cremad_emotion_model (1).h5": "cnn_cremad_emotion_model.h5",
}


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)

    moves = {name: name for name in REQUIRED} | LEGACY_NAMES
    for source_name, target_name in moves.items():
        source, target = ROOT / source_name, MODELS_DIR / target_name
        if source.exists() and not target.exists():
            shutil.move(str(source), str(target))
            print(f"moved   {source_name} -> models/{target_name}")

    missing = [name for name in REQUIRED if not (MODELS_DIR / name).exists()]
    for name in REQUIRED:
        if name not in missing:
            print(f"present models/{name}")

    if not missing:
        return 0

    print("\nMissing:")
    for name in missing:
        loaded_by, regenerate = REQUIRED[name]
        print(f"  models/{name}")
        print(f"    loaded by:  {loaded_by}")
        print(f"    regenerate: {regenerate}")
    print(
        "\nEmotion analysis will fail until these exist. Diarization, transcription,\n"
        "background events and urgency classification work without them."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
