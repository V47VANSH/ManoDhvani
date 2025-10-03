"""Diarization with embedding-based post-clustering.

pyannote's diarization pipeline over-segments: one speaker moving around a room
or changing volume comes back as two or three. This re-embeds every turn with
pyannote/embedding, clusters the per-speaker centroids, and relabels, which
collapses those duplicates back into one speaker.

The API's batch pipeline uses `manodhvani.pipeline.diarization` directly; this
extra pass is dashboard-only.
"""

from __future__ import annotations

import logging
import os
import tempfile

import numpy as np

# pyannote still reads the `np.NAN` alias that NumPy 2 removed.
if not hasattr(np, "NAN"):
    np.NAN = np.nan

import librosa
import soundfile as sf
import streamlit as st
import torch
from pyannote.audio import Model
from pyannote.audio.core.inference import Inference
from pyannote.core import Annotation, Segment
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering

from manodhvani.config import settings
from manodhvani.pipeline.diarization import get_pipeline

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Loading the speaker-embedding model...")
def _load_embedding_model() -> Inference:
    """Load pyannote/embedding, used to merge over-segmented speakers.

    The token this needs used to be read from a bare `hf_token` name that was
    never defined in this module, so every call that got here raised NameError
    and took the dashboard's diarization step down with it.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model.from_pretrained(
        settings.embedding_model, use_auth_token=settings.require_hf_token()
    )
    return Inference(model, device=device)


# ─────────────────────────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────────────────────────
def get_speaker_segments(
    audio_path: str,
    min_dur: float = 0.25,
    similarity_thr: float = 0.78,
    collar: float = 0.25,
) -> list[dict]:
    """
    Returns list[{speaker, start, end}] with clustering-based merge.

    similarity_thr : Cosine similarity threshold (0.78-0.85 good range)
    """

    diar_pipe = get_pipeline()

    # 1) Resample to 16 kHz mono (pyannote requirement)
    y, _ = librosa.load(audio_path, sr=16000, mono=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        sf.write(wf.name, y, 16000)
        wav_rs = wf.name

    raw_ann: Annotation = diar_pipe(wav_rs)
    # do NOT unlink wav_rs yet (needed for embedding crop)

    # 2) Load the embedding model used for post-clustering
    try:
        emb_model = _load_embedding_model()
    except Exception as exc:
        os.unlink(wav_rs)
        raise RuntimeError(
            f"Could not load {settings.embedding_model}. Check that HF_TOKEN is set and "
            f"that the account behind it has accepted the model's terms.\n{exc}"
        ) from exc

    # 3) Extract embeddings for every raw segment >= min_dur
    embeds, labels = [], []
    for seg, _, spk in raw_ann.itertracks(yield_label=True):
        if seg.duration < min_dur:
            continue

        try:
            # Method 1: Try direct crop
            emb = emb_model.crop(wav_rs, seg)

            # Handle pooling manually - take mean across time dimension
            if isinstance(emb, torch.Tensor):
                if emb.dim() > 1:
                    emb = emb.mean(dim=1)  # Mean pool across time dimension
                emb = emb.detach().cpu().numpy()
            else:
                # If it's already numpy, pool across the appropriate dimension
                if emb.ndim > 1:
                    emb = np.mean(emb, axis=1)

        except Exception:
            # Inference.crop fails on turns shorter than the model's receptive
            # field; fall back to running the raw model over the segment.
            logger.debug("crop() failed for %s; using the raw model", seg, exc_info=True)
            try:
                y_seg, _ = librosa.load(wav_rs, sr=16000, offset=seg.start, duration=seg.duration)
                with torch.no_grad():
                    tensor = torch.from_numpy(y_seg).unsqueeze(0).to(emb_model.device)
                    emb = emb_model.model(tensor)
                    if emb.dim() > 2:
                        emb = emb.mean(dim=2)
                    emb = emb.squeeze().detach().cpu().numpy()
            except Exception:
                logger.warning("Could not embed segment %s; skipping it", seg, exc_info=True)
                continue

        embeds.append(emb)
        labels.append(spk)

    os.unlink(wav_rs)  # cleanup resampled WAV

    if len(embeds) == 0:  # no valid segments
        return []

    embeds = np.vstack(embeds)
    uniq_raw = sorted(set(labels))

    # 4) Speaker-level centroids + agglomerative clustering
    centroid = {
        spk: embeds[[i for i, label in enumerate(labels) if label == spk]].mean(axis=0)
        for spk in uniq_raw
    }
    centroids = np.stack([centroid[spk] for spk in uniq_raw])

    if len(uniq_raw) == 1:
        # Only one speaker, no clustering needed
        label_map = {uniq_raw[0]: "SPEAKER_00"}
    else:
        dist_mat = squareform(pdist(centroids, metric="cosine"))
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=1 - similarity_thr,
        ).fit(dist_mat)
        label_map = {
            raw: f"SPEAKER_{cid:02d}" for raw, cid in zip(uniq_raw, clusterer.labels_, strict=True)
        }

    # 5) Build merged annotation
    merged = Annotation()
    for seg, _, raw_spk in raw_ann.itertracks(yield_label=True):
        if seg.duration < min_dur:
            continue
        merged[seg] = label_map[raw_spk]

    # 6) Consolidate segments per final speaker with collar merge
    final = Annotation()
    for spk in merged.labels():
        tl = merged.label_timeline(spk)
        cur = tl[0]
        for seg in tl[1:]:
            if seg.start - cur.end <= collar:
                cur = Segment(cur.start, seg.end)
            else:
                final[cur] = spk
                cur = seg
        final[cur] = spk

    # 7) Export to list[dict]
    return [
        {"speaker": spk, "start": round(seg.start, 2), "end": round(seg.end, 2)}
        for seg, _, spk in final.itertracks(yield_label=True)
        if seg.duration >= min_dur
    ]
