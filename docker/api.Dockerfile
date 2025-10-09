# ManoDhvani API.
#
# CPU-only. The image carries torch, TensorFlow and pyannote, so it is large no
# matter what; the split below at least keeps the dependency layer cached
# across source changes, which is the difference between a 20-second rebuild
# and a 15-minute one.
#
# The base is plain Debian and uv installs the interpreter, rather than using a
# python:3.10.11-* image. Two reasons: the project pins an exact patch version
# (requires-python = "==3.10.11"), so the OS image would have to be pinned to a
# matching tag forever, and Debian 11 — which is what python:3.10.11-slim is
# built on — has moved to archive, so apt-get can no longer fetch ffmpeg there.
# This way the Python version comes from pyproject.toml, one source of truth.
#
# Model weights are NOT baked in. Whisper and pyannote download theirs on first
# use into /home/app/.cache (mount a volume, or the download repeats on every
# container start), and the Keras .h5 files are mounted from ./models.

FROM debian:bookworm-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    # Keep every framework's cache under one directory so a single volume
    # covers Whisper, HuggingFace, Torch and matplotlib.
    XDG_CACHE_HOME=/home/app/.cache \
    HF_HOME=/home/app/.cache/huggingface \
    TORCH_HOME=/home/app/.cache/torch \
    MPLCONFIGDIR=/home/app/.cache/matplotlib \
    # Interpreters live outside /root so the unprivileged user can read them.
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy

# ffmpeg decodes every format the pipeline accepts; libsndfile backs soundfile.
# git is needed because openai-whisper is installed from a git ref.
RUN apt-get update && apt-get install --no-install-recommends -y \
        ffmpeg \
        libsndfile1 \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.7.3 /uv /usr/local/bin/uv

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# ---------------------------------------------------------------------------
# Dependency layer. Only the lockfile and manifest, so editing source code does
# not invalidate the multi-gigabyte install below.
# ---------------------------------------------------------------------------
FROM base AS deps

COPY pyproject.toml uv.lock .python-version README.md ./

RUN uv python install

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# ---------------------------------------------------------------------------
# Application layer.
# ---------------------------------------------------------------------------
FROM deps AS runtime

COPY src/ ./src/
COPY main.py app.py ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

RUN mkdir -p /home/app/.cache /app/models \
    && chown -R app:app /home/app /app \
    && chmod -R a+rX /opt/python

USER app

ENV PATH="/app/.venv/bin:$PATH" \
    API_HOST=0.0.0.0 \
    API_PORT=8000

EXPOSE 8000

# 127.0.0.1, not localhost: uvicorn binds IPv4 only, and localhost resolves to
# ::1 first inside the container, so a localhost probe is refused.
# start-period is generous because importing torch and TensorFlow is slow.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "manodhvani.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
