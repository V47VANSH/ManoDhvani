"""CSV log of dashboard analyses.

A local convenience for the Streamlit app; the API stores its reports in
MongoDB. The path is resolved against the repository root rather than the
working directory, and the directory is created before the file is written —
importing this module used to try to write ./data/logs.csv and raise if the
dashboard was started from anywhere that did not already have a data/ folder.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from manodhvani.config import ROOT
from manodhvani.storage.schema import utcnow

logger = logging.getLogger(__name__)

LOG_PATH = ROOT / "data" / "logs.csv"

COLUMNS = [
    "Timestamp",
    "Filename",
    "Emotion",
    "Confidence",
    "Urgency_Level",
    "Urgency_Category",
    "Urgency_Percentage",
    "Transcript",
]

MAX_DISPLAY_ROWS = 10


def _read() -> pd.DataFrame:
    if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
        try:
            return pd.read_csv(LOG_PATH)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            logger.warning("%s is unreadable; starting a fresh log", LOG_PATH)
    return pd.DataFrame(columns=COLUMNS)


def save_to_log(
    filename: str,
    emotion: str,
    confidence: float,
    urgency_level: str,
    category: str,
    percentage: float,
    transcript: str,
) -> None:
    entry = pd.DataFrame(
        [
            {
                "Timestamp": utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                "Filename": filename,
                "Emotion": emotion,
                "Confidence": round(float(confidence), 2),
                "Urgency_Level": urgency_level,
                "Urgency_Category": category,
                "Urgency_Percentage": round(float(percentage), 2),
                "Transcript": (transcript or "").strip(),
            }
        ]
    )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([entry, _read()], ignore_index=True).to_csv(LOG_PATH, index=False)


def display_log() -> None:
    frame = _read()
    if frame.empty:
        st.sidebar.write("No logs yet.")
        return

    st.sidebar.dataframe(frame.head(MAX_DISPLAY_ROWS), use_container_width=True)
    with st.sidebar.expander("Download logs"):
        st.download_button("Download CSV", frame.to_csv(index=False), file_name="call_logs.csv")
