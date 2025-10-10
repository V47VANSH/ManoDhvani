"""Single place where environment variables, model names and paths are resolved.

Settings used to be read wherever they were needed, which meant three different
.env files, two spellings of the Hugging Face token, and model weights loaded by
bare filename from whatever the working directory happened to be. Import the
module-level ``settings`` object instead:

    from manodhvani.config import settings

    client = MongoClient(settings.mongo_uri)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# src/manodhvani/config.py -> repository root. Only used to locate .env files
# and bundled weights; nothing at runtime writes here.
ROOT = Path(__file__).resolve().parents[2]

# .env holds the shared defaults, .env.local overrides them per machine.
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / ".env.local", override=True)


class ConfigError(RuntimeError):
    """A required setting is missing or a model file cannot be found."""


def redact(uri: str) -> str:
    """Strip the credentials out of a connection string.

    Used wherever a URI might reach a log or a traceback.
    """
    if "@" not in uri:
        return uri
    scheme, _, rest = uri.partition("://")
    _, _, host = rest.rpartition("@")
    return f"{scheme}://***@{host}" if scheme else f"***@{host}"


def _env(*names: str, default: str | None = None) -> str | None:
    """First non-blank value among ``names``.

    Several names are accepted per setting because the token was written as
    ``hf_token`` in .env but read as ``HF_TOKEN`` in the diarization module, so
    neither spelling can be dropped without breaking somebody's checkout.
    """
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def _env_bool(name: str, *, default: bool = False) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class StageConfig:
    """Where one model stage runs, and how to reach it if it is not here.

    Read from `<NAME>_BACKEND`, `<NAME>_URL`, `<NAME>_TOKEN` and the two
    reliability knobs. The default is always `local`, so a checkout with no
    extra configuration behaves exactly as it did before any of this existed.
    """

    name: str
    backend: str
    url: str | None = None
    token: str | None = None
    timeout: float = 120.0
    max_attempts: int = 3

    @property
    def is_remote(self) -> bool:
        return self.backend not in {"local", "ollama"}


def _stage(
    name: str, *, default_backend: str = "local", default_timeout: float = 120.0
) -> StageConfig:
    prefix = name.upper()
    return StageConfig(
        name=name,
        backend=(_env(f"{prefix}_BACKEND", default=default_backend) or default_backend).lower(),
        url=_env(f"{prefix}_URL"),
        # Falls back to HF_TOKEN so a set of Hugging Face Spaces needs one
        # credential rather than one per stage.
        token=_env(f"{prefix}_TOKEN", "HF_TOKEN", "hf_token"),
        timeout=float(_env(f"{prefix}_TIMEOUT", default=str(default_timeout))),
        max_attempts=int(_env(f"{prefix}_MAX_ATTEMPTS", default="3")),
    )


@dataclass(frozen=True, repr=False)
class Settings:
    # Storage
    mongo_uri: str = field(
        default_factory=lambda: _env(
            "MONGO_URI", "MONGODB_URI", default="mongodb://localhost:27017"
        )
    )
    mongo_db: str = field(default_factory=lambda: _env("MONGO_DB", default="emergency_calls"))
    mongo_collection: str = field(
        default_factory=lambda: _env("MONGO_COLLECTION", default="call_reports")
    )

    # Credentials
    hf_token: str | None = field(default_factory=lambda: _env("HF_TOKEN", "hf_token"))
    twilio_account_sid: str | None = field(default_factory=lambda: _env("TWILIO_ACCOUNT_SID"))
    twilio_auth_token: str | None = field(default_factory=lambda: _env("TWILIO_AUTH_TOKEN"))
    twilio_phone_number: str | None = field(default_factory=lambda: _env("TWILIO_PHONE_NUMBER"))
    # Public https:// origin Twilio can reach — an ngrok/Cloudflare tunnel in
    # development. Twilio dials the Media Stream from its own network, so a
    # localhost URL in the TwiML silently never connects.
    public_base_url: str | None = field(default_factory=lambda: _env("PUBLIC_BASE_URL"))

    # Models
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", default="base"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", default="gemma3:4b"))
    ollama_host: str = field(
        default_factory=lambda: _env("OLLAMA_HOST", default="http://localhost:11434")
    )
    diarization_model: str = field(
        default_factory=lambda: _env(
            "DIARIZATION_MODEL", default="pyannote/speaker-diarization-3.1"
        )
    )
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", default="pyannote/embedding")
    )
    yamnet_handle: str = field(
        default_factory=lambda: _env("YAMNET_HANDLE", default="https://tfhub.dev/google/yamnet/1")
    )
    models_dir: Path = field(default_factory=lambda: ROOT / _env("MODELS_DIR", default="models"))

    # Model backends. Each stage runs in-process by default and can be moved
    # behind an HTTP service without touching the pipeline; see providers/.
    transcription: StageConfig = field(default_factory=lambda: _stage("transcription"))
    diarization: StageConfig = field(
        # Diarization is the slowest stage, so a remote one gets longer.
        default_factory=lambda: _stage("diarization", default_timeout=300.0)
    )
    emotion: StageConfig = field(default_factory=lambda: _stage("emotion"))
    classification: StageConfig = field(
        default_factory=lambda: _stage("classification", default_backend="ollama")
    )
    # Model name for the openai backend; the ollama backend uses OLLAMA_MODEL.
    classification_model: str = field(
        default_factory=lambda: _env("CLASSIFICATION_MODEL", default="gpt-4o-mini")
    )

    # API server
    api_host: str = field(default_factory=lambda: _env("API_HOST", default="0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(_env("API_PORT", default="8000")))
    api_reload: bool = field(default_factory=lambda: _env_bool("API_RELOAD"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", default="INFO"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in _env("CORS_ORIGINS", default="http://localhost:3000").split(",")
            if origin.strip()
        )
    )
    # Uploads are held in memory while ffmpeg/librosa read them, and the whole
    # pipeline runs before the response returns. Without a ceiling a single
    # large file can exhaust the container.
    max_upload_bytes: int = field(
        default_factory=lambda: int(_env("MAX_UPLOAD_MB", default="100")) * 1024 * 1024
    )

    # Fields whose value must never be printed. A default dataclass repr puts
    # the whole object into any traceback that mentions it, which is how a
    # MongoDB Atlas password ends up in a CI log.
    _SECRET_FIELDS = (
        "hf_token",
        "twilio_auth_token",
        "twilio_account_sid",
        "mongo_uri",
    )

    def __repr__(self) -> str:
        parts = []
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if name in self._SECRET_FIELDS and value:
                value = redact(str(value)) if name == "mongo_uri" else "***"
            parts.append(f"{name}={value!r}")
        return f"Settings({', '.join(parts)})"

    def model_path(self, filename: str) -> Path:
        """Locate a weights file, falling back to the old repo-root location."""
        for candidate in (self.models_dir / filename, ROOT / filename):
            if candidate.exists():
                return candidate
        raise ConfigError(
            f"{filename} not found in {self.models_dir} or {ROOT}. "
            "Run: uv run python -m manodhvani.scripts.setup_models"
        )

    def media_stream_url(self, call_sid: str) -> str:
        """wss:// URL Twilio should stream this call's audio to."""
        if not self.public_base_url:
            raise ConfigError(
                "PUBLIC_BASE_URL is not set. Twilio dials the Media Stream from its "
                "own network and cannot reach localhost. Expose the API with a tunnel "
                "(e.g. `ngrok http 8000`) and set PUBLIC_BASE_URL to the https:// URL."
            )
        base = self.public_base_url.rstrip("/")
        scheme = "wss" if base.startswith("https://") else "ws"
        host = base.split("://", 1)[-1]
        return f"{scheme}://{host}/websocket/call/{call_sid}"

    def require_hf_token(self) -> str:
        if not self.hf_token:
            raise ConfigError(
                "HF_TOKEN is not set. Create a token at "
                "https://huggingface.co/settings/tokens, accept the terms on "
                "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0, "
                "then add it to .env"
            )
        return self.hf_token


settings = Settings()
