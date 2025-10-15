# ManoDhvani transcription service.
#
# Hugging Face Spaces (Docker SDK) build this file and expect the app to listen
# on 7860, which is why that is the default PORT. It runs anywhere else that
# takes a container too - set PORT to override.

FROM python:3.10-slim

# No comments inside the ENV below. Docker joins a multi-line instruction and
# then parses each token as key=value, so an embedded `#` fails the whole build
# with "Syntax error - can't find = in #".
#
# Spaces run as uid 1000 with HOME=/home/user, so every model cache is pointed
# somewhere that user can write - otherwise the first request on a cold Space
# fails trying to download weights into a root-owned directory.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=7860 \
    HOME=/home/user \
    XDG_CACHE_HOME=/home/user/.cache \
    HF_HOME=/home/user/.cache/huggingface \
    TORCH_HOME=/home/user/.cache/torch \
    MPLCONFIGDIR=/home/user/.cache/matplotlib

# ffmpeg decodes every format the service accepts; libsndfile backs soundfile.
# git is needed where a requirement is installed from a git ref.
RUN apt-get update && apt-get install --no-install-recommends -y \
        ffmpeg \
        libsndfile1 \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 user
USER user
WORKDIR /home/user/app

ENV PATH="/home/user/.local/bin:$PATH"

COPY --chown=user requirements.txt ./
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user app.py ./

EXPOSE 7860

# 127.0.0.1, not localhost: uvicorn binds IPv4 only and localhost resolves to
# ::1 first inside the container, so a localhost probe is refused.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
