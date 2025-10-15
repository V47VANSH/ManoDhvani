"""Push the model services to Hugging Face Spaces, and the weights to a model repo.

    uv run manodhvani-deploy --dry-run      # see what it would do
    uv run manodhvani-deploy                # create private Spaces and upload

Creates one Docker Space per service in `services/`, plus a model repo holding
the two emotion `.h5` files so the emotion Space can fetch its own weights
rather than needing a mounted volume.

Spaces are created **private** by default. A public Space with no SERVICE_TOKEN
is an open inference endpoint that anyone can find and run audio through on
your compute budget; `--public` exists, but it should be a decision rather than
a default.

Idempotent: re-running updates the files in place. Secrets are never uploaded;
it prints which ones to set and where, because a token committed to a Space
repository is a token you have to rotate.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from manodhvani.config import ROOT, settings

SERVICES_DIR = ROOT / "services"

# Files a Space needs; anything else in the directory is left behind.
SPACE_FILES = ("app.py", "Dockerfile", "requirements.txt", "README.md")

EMOTION_WEIGHTS = ("ravdess_final_model.h5", "ravdess_cremad_focal_bilstm.h5")

TOKEN_URL = "https://huggingface.co/settings/tokens"


@dataclass(frozen=True)
class Service:
    name: str
    repo: str
    env_prefix: str
    # Secrets the operator must set in the Space settings after it is created.
    secrets: tuple[str, ...] = ()

    @property
    def source(self) -> Path:
        return SERVICES_DIR / self.name


SERVICES = (
    Service("transcription", "manodhvani-transcription", "TRANSCRIPTION", ("SERVICE_TOKEN",)),
    Service(
        "diarization",
        "manodhvani-diarization",
        "DIARIZATION",
        # Without HF_TOKEN pyannote returns no pipeline and every request 503s.
        ("HF_TOKEN", "SERVICE_TOKEN"),
    ),
    Service("emotion", "manodhvani-emotion", "EMOTION", ("HF_MODEL_REPO", "SERVICE_TOKEN")),
)

MODEL_REPO = "manodhvani-emotion-weights"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy the model services to Hugging Face.")
    parser.add_argument(
        "--only",
        choices=[s.name for s in SERVICES],
        action="append",
        help="Deploy just this service; repeatable. Default is all of them.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create Spaces publicly. Without SERVICE_TOKEN that is an open endpoint.",
    )
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Do not create or upload the emotion weights model repo.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and stop.")
    return parser.parse_args(argv)


def stored_token() -> str | None:
    """The token `huggingface-cli login` wrote, read from its file.

    Read directly rather than through the library, because HfApi(token=None)
    falls back to the HF_TOKEN environment variable — so asking it for "the
    stored token" returns the .env one and the fallback below tests the same
    credential twice.
    """
    from huggingface_hub import constants

    path = Path(getattr(constants, "HF_TOKEN_PATH", ""))
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _try_whoami(token: str | None):
    """Return (api, info) for a token, or (None, first line of the error)."""
    from huggingface_hub import HfApi

    if token is None:
        return None, "no token found"

    api = HfApi(token=token)
    try:
        return api, api.whoami()
    except Exception as exc:
        # requests.HTTPError, HfHubHTTPError, or a plain connection failure —
        # they are all "we cannot publish", and the first line is the useful bit.
        return None, str(exc).splitlines()[0]


def whoami():
    """Confirm who we are about to publish as, and fail clearly if we cannot.

    Tries HF_TOKEN first, then whatever `huggingface-cli login` stored. That
    order matters: huggingface_hub gives HF_TOKEN precedence over the stored
    credential, so a stale token in .env silently shadows a fresh login and the
    failure looks as though the login did not work.
    """
    attempts: list[tuple[str, str]] = []

    if settings.hf_token:
        api, result = _try_whoami(settings.hf_token)
        if api is not None:
            return api, result, "HF_TOKEN"
        attempts.append(("HF_TOKEN (from .env)", result))

    api, result = _try_whoami(stored_token())
    if api is not None:
        if settings.hf_token:
            print(
                "Note: HF_TOKEN in .env is not valid; using the token from "
                "`huggingface-cli login` instead.",
                "      Update .env too, or diarization keeps failing.",
                sep="\n",
                end="\n\n",
            )
        return api, result, "huggingface-cli login"
    attempts.append(("huggingface-cli login", result))

    detail = "\n".join(f"    {source}: {error}" for source, error in attempts)
    raise SystemExit(
        "Could not authenticate with Hugging Face.\n\n"
        f"{detail}\n\n"
        f"Create a token with write access at\n    {TOKEN_URL}\n\n"
        "then, in your own terminal (do not paste a token into a chat):\n"
        "    huggingface-cli login\n\n"
        "and put the same value in .env as HF_TOKEN, because HF_TOKEN takes\n"
        "precedence over the stored login."
    )


def plan(args: argparse.Namespace) -> list[Service]:
    chosen = [s for s in SERVICES if not args.only or s.name in args.only]
    missing = [s.name for s in chosen if not s.source.is_dir()]
    if missing:
        raise SystemExit(f"No such service directory: {', '.join(missing)}")
    return chosen


def space_url(user: str, repo: str) -> str:
    """The hostname a Space is served from, which is not its repo URL."""
    slug = f"{user}-{repo}".lower().replace("_", "-").replace(".", "-")
    return f"https://{slug}.hf.space"


def upload_space(api, service: Service, user: str, *, private: bool) -> str:
    repo_id = f"{user}/{service.repo}"
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(service.source),
        # Only the files a Space builds from; keeps stray local artefacts out.
        allow_patterns=list(SPACE_FILES),
        commit_message="Deploy ManoDhvani model service",
    )
    return repo_id


def upload_weights(api, user: str, *, private: bool) -> str | None:
    repo_id = f"{user}/{MODEL_REPO}"
    present = [name for name in EMOTION_WEIGHTS if (settings.models_dir / name).is_file()]
    if not present:
        print(
            f"  ! no weights found in {settings.models_dir}; skipping the model repo.",
            "    The emotion Space will answer 503 until it has them.",
            sep="\n",
        )
        return None

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    for name in present:
        size_mb = (settings.models_dir / name).stat().st_size / (1024 * 1024)
        print(f"  uploading {name} ({size_mb:.0f} MB) ...")
        api.upload_file(
            path_or_fileobj=str(settings.models_dir / name),
            path_in_repo=name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Add {name}",
        )
    return repo_id


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    chosen = plan(args)
    private = not args.public

    if args.dry_run:
        print("Plan (--dry-run, nothing will be created):\n")
        for service in chosen:
            print(f"  space  {service.repo:<28} from services/{service.name}")
        if not args.skip_weights:
            print(f"  model  {MODEL_REPO:<28} from {settings.models_dir}")
        print(f"\n  visibility: {'private' if private else 'PUBLIC'}")
        return 0

    api, info, source = whoami()
    user = info["name"]
    role = info.get("auth", {}).get("accessToken", {}).get("role")
    print(f"Publishing as {user} via {source} (token role: {role or 'unknown'})\n")
    if role == "read":
        raise SystemExit(f"That token is read-only. Create one with write access at {TOKEN_URL}")

    env_lines: list[str] = []
    weights_repo = None

    if not args.skip_weights:
        print(f"Model repo {MODEL_REPO}:")
        weights_repo = upload_weights(api, user, private=private)
        if weights_repo:
            print(f"  -> https://huggingface.co/{weights_repo}")
        print()

    for service in chosen:
        print(f"Space {service.repo}:")
        repo_id = upload_space(api, service, user, private=private)
        url = space_url(user, service.repo)
        print(f"  -> https://huggingface.co/spaces/{repo_id}")
        print(f"     endpoint: {url}")
        if service.secrets:
            print(f"     set secrets: {', '.join(service.secrets)}")
        env_lines += [
            f"{service.env_prefix}_BACKEND=manodhvani",
            f"{service.env_prefix}_URL={url}",
        ]
        print()

    print("=" * 72)
    print("Add to .env once each Space has finished building:\n")
    print("\n".join(env_lines))
    if weights_repo:
        print(f"\nSet HF_MODEL_REPO={weights_repo} in the emotion Space's settings.")
    print(
        "\nSet SERVICE_TOKEN as a Secret on each Space and as the matching",
        "<STAGE>_TOKEN here, or the endpoints are open to anyone who reaches them.",
        sep="\n",
    )
    if not private:
        print("\nThese Spaces are PUBLIC.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
