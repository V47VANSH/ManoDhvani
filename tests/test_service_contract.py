"""The services duplicate feature extraction; these tests keep it honest.

A Hugging Face Space is its own git repository, so `services/emotion/app.py`
cannot import `manodhvani.pipeline.emotion` — the MFCC parameters, the label
order and the 3-second crop are copied. That duplication is load-bearing: if
the two drift, the same audio gets a different answer depending on whether the
model ran in-process or behind the API, and nothing else would notice.

The service modules are read as source rather than imported, because importing
them needs TensorFlow, torch and pyannote at once.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SERVICES = Path(__file__).resolve().parents[1] / "services"


def constants(path: Path) -> dict:
    """Module-level literal assignments, without importing the module.

    Handles `A, B = 1, 2` as well as `A = 1`, because the services use both.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict = {}

    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            continue  # not a literal; nothing we need to compare

        if isinstance(target, ast.Name):
            found[target.id] = value
        elif isinstance(target, ast.Tuple) and isinstance(value, tuple):
            for element, item in zip(target.elts, value, strict=False):
                if isinstance(element, ast.Name):
                    found[element.id] = item
    return found


def logical_lines(path: Path):
    """Yield (line number, instruction) with continuations joined, comments dropped.

    Mirrors how Docker reads a Dockerfile: a trailing backslash continues the
    instruction, and a line that is *only* a comment is stripped before the
    join — which is exactly why a comment in the middle of one is not.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    buffer: list[str] = []
    start = 0

    for number, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if not buffer:
            start = number

        buffer.append(raw)
        if not raw.rstrip().endswith("\\"):
            joined = " ".join(part.rstrip().rstrip("\\").strip() for part in buffer)
            yield start, joined
            buffer = []

    if buffer:
        yield start, " ".join(part.rstrip().rstrip("\\").strip() for part in buffer)


@pytest.fixture(scope="module")
def emotion_service() -> dict:
    return constants(SERVICES / "emotion" / "app.py")


class TestEmotionServiceMatchesThePipeline:
    def test_label_order_matches(self, emotion_service):
        """Label order is fixed by training; a mismatch silently mislabels."""
        from manodhvani.pipeline import emotion

        assert tuple(emotion_service["SEGMENT_LABELS"]) == emotion.RAVDESS_LABELS
        assert tuple(emotion_service["CALL_LABELS"]) == emotion.CREMAD_LABELS

    def test_feature_parameters_match(self, emotion_service):
        from manodhvani.pipeline import emotion

        assert emotion_service["SEGMENT_SAMPLE_RATE"] == emotion.RAVDESS_SAMPLE_RATE
        assert emotion_service["SEGMENT_FRAMES"] == emotion.RAVDESS_FRAMES
        assert emotion_service["SEGMENT_MFCC"] == emotion.RAVDESS_MFCC
        assert emotion_service["CALL_FRAMES"] == emotion.CREMAD_FRAMES

    def test_the_training_crop_matches(self, emotion_service):
        from manodhvani.pipeline import emotion

        assert emotion_service["CALL_OFFSET"] == emotion.CREMAD_OFFSET
        assert emotion_service["CALL_DURATION"] == emotion.CREMAD_DURATION

    def test_label_aliases_match(self, emotion_service):
        """Both sides must normalise "fearful" to "fear" identically."""
        from manodhvani.pipeline.emotion import _ALIASES

        assert emotion_service["ALIASES"] == _ALIASES

    def test_weights_filenames_match(self, emotion_service):
        assert emotion_service["CALL_MODEL"] == "ravdess_cremad_focal_bilstm.h5"
        assert emotion_service["SEGMENT_MODEL"] == "ravdess_final_model.h5"


class TestDiarizationService:
    def test_sample_rate_and_minimum_match(self):
        from manodhvani.pipeline import diarization
        from manodhvani.utils.audio import TARGET_SAMPLE_RATE

        found = constants(SERVICES / "diarization" / "app.py")
        assert found["SAMPLE_RATE"] == TARGET_SAMPLE_RATE
        assert found["MIN_SEGMENT_SECONDS"] == diarization.MIN_SEGMENT_SECONDS


class TestEveryServiceFollowsTheContract:
    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_has_the_files_a_space_needs(self, service):
        directory = SERVICES / service
        for filename in ("app.py", "Dockerfile", "requirements.txt", "README.md"):
            assert (directory / filename).is_file(), f"{service}/{filename} is missing"

    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_readme_has_space_front_matter(self, service):
        """Spaces read `sdk` and `app_port` from the README front matter."""
        text = (SERVICES / service / "README.md").read_text(encoding="utf-8")

        assert text.startswith("---\n")
        front_matter = text.split("---")[1]
        assert "sdk: docker" in front_matter
        assert "app_port: 7860" in front_matter

    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_listens_on_the_port_spaces_expect(self, service):
        assert "PORT=7860" in (SERVICES / service / "Dockerfile").read_text(encoding="utf-8")

    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_health_probe_uses_an_ipv4_literal(self, service):
        """uvicorn binds IPv4 only; a localhost probe resolves to ::1 and fails."""
        dockerfile = (SERVICES / service / "Dockerfile").read_text(encoding="utf-8")
        assert "127.0.0.1" in dockerfile
        assert "http://localhost" not in dockerfile

    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_env_instructions_have_no_embedded_comment(self, service):
        """Docker joins a multi-line instruction before parsing its tokens.

        A `#` anywhere inside an ENV — on its own continuation line or trailing
        one — is then read as a key=value pair, and the whole build dies with
        "Syntax error - can't find = in #". Nothing short of an actual build
        catches it, which is how three unbuildable Dockerfiles got committed.
        """
        path = SERVICES / service / "Dockerfile"

        for number, instruction in logical_lines(path):
            keyword = instruction.split(maxsplit=1)[0].upper()
            if keyword == "ENV" and "#" in instruction:
                pytest.fail(
                    f"{service}/Dockerfile:{number} ENV contains a comment: {instruction[:120]}"
                )

    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_does_not_import_the_main_package(self, service):
        """A Space cannot resolve `manodhvani`; importing it would fail there."""
        tree = ast.parse((SERVICES / service / "app.py").read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("manodhvani"):
                pytest.fail(f"{service}/app.py imports {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("manodhvani"), (
                        f"{service}/app.py imports {alias.name}"
                    )

    @pytest.mark.parametrize(
        ("service", "route"),
        [
            ("transcription", "/v1/transcribe"),
            ("diarization", "/v1/diarize"),
            ("emotion", "/v1/emotion"),
        ],
    )
    def test_exposes_the_documented_route(self, service, route):
        source = (SERVICES / service / "app.py").read_text(encoding="utf-8")
        assert f'"{route}"' in source
        assert '"/health"' in source

    @pytest.mark.parametrize("service", ["transcription", "diarization", "emotion"])
    def test_auth_reads_the_header_not_a_query_parameter(self, service):
        """`authorization: str = None` would be a query param, and always pass."""
        source = (SERVICES / service / "app.py").read_text(encoding="utf-8")
        assert "Annotated[str | None, Header()]" in source
