"""Single place where environment variables, model names and paths are resolved.

Settings used to be read wherever they were needed, which meant three different
.env files, two spellings of the Hugging Face token, and model weights loaded by
bare filename from whatever the working directory happened to be. Import the
module-level ``settings`` object instead:

    from config import settings

    client = MongoClient(settings.mongo_uri)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

# .env holds the shared defaults, .env.local overrides them per machine.
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / ".env.local", override=True)


class ConfigError(RuntimeError):
    """A required setting is missing or a model file cannot be found."""


def _env(*names: str, default: str | None = None) -> str | None:
    """First non-blank value among ``names``.

    Several names are accepted per setting because the token was written as
    ``hf_token`` in .env but read as ``HF_TOKEN`` in diarization.py, so neither
    spelling can be dropped without breaking somebody's checkout.
    """
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


@dataclass(frozen=True)
class Settings:
    # Storage
    mongo_uri: str = field(
        default_factory=lambda: _env("MONGO_URI", "MONGODB_URI", default="mongodb://localhost:27017")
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

    # Models
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", default="base"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", default="gemma3:4b"))
    ollama_host: str = field(
        default_factory=lambda: _env("OLLAMA_HOST", default="http://localhost:11434")
    )
    diarization_model: str = field(
        default_factory=lambda: _env("DIARIZATION_MODEL", default="pyannote/speaker-diarization-3.1")
    )
    yamnet_handle: str = field(
        default_factory=lambda: _env("YAMNET_HANDLE", default="https://tfhub.dev/google/yamnet/1")
    )
    models_dir: Path = field(default_factory=lambda: ROOT / _env("MODELS_DIR", default="models"))

    # API server
    api_host: str = field(default_factory=lambda: _env("API_HOST", default="0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(_env("API_PORT", default="8000")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in _env("CORS_ORIGINS", default="http://localhost:3000").split(",")
            if origin.strip()
        )
    )

    def model_path(self, filename: str) -> Path:
        """Locate a weights file, falling back to the old repo-root location."""
        for candidate in (self.models_dir / filename, ROOT / filename):
            if candidate.exists():
                return candidate
        raise ConfigError(
            f"{filename} not found in {self.models_dir} or {ROOT}. "
            "Run: python scripts/setup_models.py"
        )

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
