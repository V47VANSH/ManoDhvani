# Archive

Scripts and notebooks from earlier stages of the project. Nothing here is imported by the
running application — it is kept so the models and the design decisions can be traced back.

**experiments/** — feature engineering and audio-processing scratch work from while the
emotion model was being built: `feature_extract.py` (the openSMILE/librosa feature dump that
produced `audio_features.csv`), `Audio_processing_1.py`, `background_data.py`,
`background_form.py`, `test_background.py`, `temp.py`, `test.py`.

**prototypes/** — entry points that have since been replaced. `maiin-api.py` was the first
FastAPI draft before `main.py`; `old-main.py` was the original CLI; `app.py` was an early
Streamlit shell superseded by the one in the repo root; `whatsapp.py` was a PyWhatKit
notification spike that was dropped in favour of the report API.

**notebooks/** — `emotion-model-training.ipynb` trained `ravdess_final_model.h5` and
`ravdess_cremad_focal_bilstm.h5`; `feature-exploration.ipynb` was used to pick the MFCC
window and check class balance.

## Re-training the emotion model

The notebook expects RAVDESS and CREMA-D extracted into `AudioWAV/`. Those corpora are no
longer committed (they were 7,500 files), so download them from their official sources first:

- RAVDESS — https://zenodo.org/record/1188976
- CREMA-D — https://github.com/CheyneyComputerScience/CREMA-D
