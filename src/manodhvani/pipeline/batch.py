"""The batch pipeline: a completed recording becomes a stored report.

    audio -> diarization -+-> per-segment transcript + emotion -+
                          |                                     +-> LLM -> report
                          +-> whole-call transcript ------------+

Every stage goes through `manodhvani.providers`, so each model may be running
in this process or behind an HTTP service without any change here. Audio is
passed as an `AudioRef`, which converts between arrays, bytes and paths lazily —
a local backend gets the array it wants with no encoding, a remote one gets WAV
bytes encoded once.

Every stage degrades rather than aborts. A call that could not be diarized is
still worth transcribing and classifying; an unreachable emotion service should
not lose the transcript. Stage failures are recorded on the report under
``warnings`` so a dispatcher can see the analysis was partial instead of
reading a confident-looking but empty result.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydub import AudioSegment

from manodhvani import providers
from manodhvani.pipeline import transcription
from manodhvani.pipeline.visualisation import visualise_audio
from manodhvani.providers.base import AudioRef, EmotionPrediction
from manodhvani.storage import repository
from manodhvani.storage.schema import Report, Segment, utcnow
from manodhvani.utils.audio import segment_to_array

logger = logging.getLogger(__name__)

# Turns longer than this are split before emotion classification, so one long
# statement does not collapse to a single label.
LONG_SEGMENT_SECONDS = 10.0
SUBCHUNK_MS = 5000


def analyse_recording(
    audio_path: str,
    call_sid: str,
    from_no: str | None = None,
    *,
    store: bool = True,
) -> Report:
    """Run the full pipeline over one recording.

    Args:
        audio_path: the recording, in any format ffmpeg reads.
        call_sid: unique id for this call; re-running overwrites the report.
        from_no: caller's number, when the call came in over telephony.
        store: write to MongoDB. False is for callers that only want analysis.

    Returns:
        The report, stored or not.
    """
    report = Report(
        call_sid=call_sid, name=Path(audio_path).name, from_no=from_no, timestamp=utcnow()
    )
    warnings = report.warnings

    y, sr = transcription.load_audio(audio_path)
    if y is None:
        raise ValueError(f"Could not decode audio file: {audio_path}")

    # One AudioRef for the whole call, so the decode above is not repeated and
    # a remote backend encodes the WAV body once however many stages want it.
    audio = AudioRef.from_path(audio_path)

    # The whole-call transcript. Kept separate from the per-segment ones below
    # so a diarization failure cannot take the transcript down with it.
    report.transcript = _stage(
        "transcription", warnings, "", lambda: providers.get_transcriber().transcribe(audio).text
    )

    report.segments = _stage("diarization", warnings, [], lambda: _analyse_segments(audio_path))

    whole_call = _stage(
        "emotion",
        warnings,
        EmotionPrediction.unknown(),
        lambda: providers.get_emotion_recogniser(whole_call=True).predict(audio),
    )
    report.emotion = whole_call.label
    report.emotion_confidence = whole_call.confidence
    report.emotion_probs = whole_call.probabilities

    result = providers.get_classifier().classify(report.transcript)
    if "error" in result:
        warnings.append(f"classification: {result['error']}")
    report.category = result["category"]
    report.urgency = result["urgency"]
    report.summary = result["summary"]
    report.details = result["details"]

    if store:
        _store_media(report, audio_path, y, sr, warnings)

    if warnings:
        logger.warning("Report %s completed with warnings: %s", call_sid, "; ".join(warnings))
    if store:
        repository.save_report(report)

    return report


def _analyse_segments(audio_path: str) -> list[Segment]:
    """Diarize, then transcribe and classify each speaker turn.

    The emotion list is rebuilt per turn. It used to be accumulated across the
    whole call in one list that every segment held a reference to, so after the
    loop finished every segment reported every other segment's predictions.
    """
    turns = providers.get_diarizer().diarize(AudioRef.from_path(audio_path))
    if not turns:
        return []

    audio = AudioSegment.from_file(audio_path)
    transcriber = providers.get_transcriber()
    segments: list[Segment] = []

    for turn in turns:
        start_ms, end_ms = int(turn.start * 1000), int(turn.end * 1000)
        chunk = audio[start_ms:end_ms]
        if len(chunk) == 0:
            continue

        chunk_audio = AudioRef.from_array(*segment_to_array(chunk))

        try:
            text = transcriber.transcribe(chunk_audio).text
        except Exception:
            logger.exception("Could not transcribe segment %s", turn)
            text = ""

        label, confidence = _segment_emotion(chunk)
        segments.append(
            Segment(
                speaker=turn.speaker,
                start=turn.start,
                end=turn.end,
                transcript=text,
                emotion=label,
                confidence=confidence,
            )
        )

    return segments


def _segment_emotion(chunk: AudioSegment) -> tuple[str, float]:
    """Dominant emotion for one turn, averaged over sub-chunks if it is long."""
    recogniser = providers.get_emotion_recogniser(whole_call=False)

    predictions = []
    for window in _split(chunk):
        try:
            predictions.append(recogniser.predict(AudioRef.from_array(*segment_to_array(window))))
        except Exception:
            logger.exception("Emotion prediction failed for a segment")

    if not predictions:
        return "unknown", 0.0

    # Average the probability vectors rather than voting on labels, so a turn
    # that is 60% mildly-fearful does not lose to one confident outlier window.
    totals: dict[str, float] = {}
    for prediction in predictions:
        for label, probability in prediction.probabilities.items():
            totals[label] = totals.get(label, 0.0) + probability

    if not totals:
        return "unknown", 0.0
    best = max(totals, key=totals.__getitem__)
    return best, totals[best] / len(predictions)


def _split(chunk: AudioSegment) -> list[AudioSegment]:
    if len(chunk) <= LONG_SEGMENT_SECONDS * 1000:
        return [chunk]
    return [chunk[i : i + SUBCHUNK_MS] for i in range(0, len(chunk), SUBCHUNK_MS)]


def _store_media(report: Report, audio_path: str, y, sr: int, warnings: list[str]) -> None:
    """Put the source audio and the plots in GridFS.

    ``y``/``sr`` are the full recording. An earlier version reused the loop
    variable from the diarization pass here, so the stored waveform and
    spectrogram were rendered from whichever speaker turn happened to be last.
    """
    try:
        report.audio = repository.save_media(
            Path(audio_path).read_bytes(), f"{report.name}.wav", "audio/wav"
        )
    except Exception as exc:
        logger.exception("Could not store source audio")
        warnings.append(f"audio storage: {exc}")

    try:
        waveform, spectrogram = visualise_audio(y, sr)
        report.waveform = repository.save_media(
            waveform.read(), f"{report.name}_waveform.png", "image/png"
        )
        report.spectrogram = repository.save_media(
            spectrogram.read(), f"{report.name}_spectrogram.png", "image/png"
        )
    except Exception as exc:
        logger.exception("Could not render plots")
        warnings.append(f"visualisation: {exc}")


def _stage(name: str, warnings: list[str], fallback, func):
    """Run one stage, recording a warning and falling back if it raises."""
    try:
        return func()
    except Exception as exc:
        logger.exception("Stage %r failed", name)
        warnings.append(f"{name}: {type(exc).__name__}: {exc}")
        return fallback
