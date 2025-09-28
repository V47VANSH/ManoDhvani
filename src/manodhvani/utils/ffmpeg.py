"""Make sure an ffmpeg binary is reachable before anything tries to decode audio.

librosa, pydub and Whisper all shell out to ffmpeg. On Linux and macOS it is
expected to be installed by the image or the package manager; the previous
version of this module ran `sudo apt-get install` on import, which is not
something a library should do to the machine it happens to be imported on.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

WINDOWS_BUILD_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"

_checked = False


class FfmpegMissing(RuntimeError):
    """ffmpeg is not on PATH and could not be installed automatically."""


def is_ffmpeg_installed() -> bool:
    return shutil.which("ffmpeg") is not None


def ensure_ffmpeg(*, download_on_windows: bool = True) -> None:
    """Return once ffmpeg is on PATH, raising if it cannot be made so.

    Only Windows gets an automatic download, because there is no system package
    manager to defer to. Everywhere else a missing binary is a deployment
    problem and is reported as one rather than silently escalating to sudo.
    """
    global _checked
    if _checked or is_ffmpeg_installed():
        _checked = True
        return

    if platform.system() == "Windows" and download_on_windows:
        _download_windows_build()
        if is_ffmpeg_installed():
            _checked = True
            return

    raise FfmpegMissing(
        "ffmpeg was not found on PATH. Install it with your package manager "
        "(`apt-get install ffmpeg`, `brew install ffmpeg`) or use the Docker "
        "image, which bundles it."
    )


def _download_windows_build() -> None:
    bin_dir = Path.cwd() / "bin"
    bin_dir.mkdir(exist_ok=True)
    zip_path = bin_dir / "ffmpeg.zip"

    logger.info("ffmpeg not found; downloading a local build into %s", bin_dir)
    urllib.request.urlretrieve(WINDOWS_BUILD_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(bin_dir)
    zip_path.unlink()

    # The archive nests the binaries under a versioned directory; lift the one
    # we need up to bin/ so a single PATH entry is enough.
    for candidate in bin_dir.rglob("ffmpeg.exe"):
        target = bin_dir / "ffmpeg.exe"
        if candidate != target:
            shutil.copyfile(candidate, target)
        break

    os.environ["PATH"] = f"{os.environ.get('PATH', '')}{os.pathsep}{bin_dir}"


def run_ffmpeg(args: list[str], stdin_bytes: bytes | None = None) -> bytes:
    """Run ffmpeg and return stdout, raising with its stderr on failure.

    Callers used to read stdout unconditionally and treat any stderr output as
    an error, but ffmpeg writes its banner to stderr on every successful run.
    The exit code is the only reliable signal.
    """
    ensure_ffmpeg()
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
        input=stdin_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg exited {proc.returncode}: {proc.stderr.decode(errors='replace').strip()}"
        )
    return proc.stdout
