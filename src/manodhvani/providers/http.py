"""Shared HTTP client for the remote model backends.

Everything a call to somebody else's inference service needs and an in-process
call does not: timeouts, retries with backoff, an Authorization header, and
error mapping so a 503 from a sleeping Hugging Face Space surfaces as the same
ProviderError as a missing weights file.

Hugging Face Spaces on the free tier sleep after inactivity and return 503
while they wake, which can take the better part of a minute. That is treated as
retryable rather than fatal, because on a cold Space the first request after a
quiet period would otherwise always fail.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from manodhvani.providers.base import ProviderError

logger = logging.getLogger(__name__)

# Statuses worth trying again: the service is starting, overloaded, rate
# limited, or a gateway in front of it is unhappy. A 4xx that is not 429 means
# we sent something wrong, and retrying sends the same wrong thing.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RemoteEndpoint:
    """Where a model lives and how to talk to it."""

    url: str
    token: str | None = None
    timeout: float = 120.0
    max_attempts: int = 3
    backoff: float = 2.0

    def headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def endpoint(self, path: str) -> str:
        return f"{self.url.rstrip('/')}/{path.lstrip('/')}"


class RemoteClient:
    """A small retrying JSON client bound to one endpoint."""

    def __init__(self, endpoint: RemoteEndpoint, *, stage: str) -> None:
        self.endpoint = endpoint
        self.stage = stage
        # Connect timeout stays short so an unreachable host fails fast; the
        # read timeout is long because inference is the slow part.
        self._client = httpx.Client(
            timeout=httpx.Timeout(endpoint.timeout, connect=10.0),
            headers=endpoint.headers(),
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def post_audio(self, path: str, audio: bytes, filename: str = "audio.wav") -> dict[str, Any]:
        return self._request("POST", path, files={"audio": (filename, audio, "audio/wav")})

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, json=payload)

    def get_json(self, path: str) -> dict[str, Any]:
        return self._request("GET", path)

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = self.endpoint.endpoint(path)
        last: Exception | None = None

        for attempt in range(1, self.endpoint.max_attempts + 1):
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.RequestError as exc:
                last = exc
                logger.warning(
                    "%s: %s %s failed (%s), attempt %d/%d",
                    self.stage,
                    method,
                    url,
                    exc.__class__.__name__,
                    attempt,
                    self.endpoint.max_attempts,
                )
                self._sleep(attempt)
                continue

            if response.status_code in RETRYABLE_STATUS:
                last = ProviderError(f"{self.stage}: {url} returned {response.status_code}")
                logger.warning(
                    "%s: %s returned %d, attempt %d/%d",
                    self.stage,
                    url,
                    response.status_code,
                    attempt,
                    self.endpoint.max_attempts,
                )
                self._sleep(attempt)
                continue

            if response.is_error:
                # Not retryable: surface the service's own message, which is
                # usually more useful than the status code alone.
                raise ProviderError(
                    f"{self.stage}: {url} returned {response.status_code}: {_detail(response)}"
                )

            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderError(
                    f"{self.stage}: {url} returned a non-JSON body: {response.text[:200]!r}"
                ) from exc

            if not isinstance(body, dict):
                raise ProviderError(
                    f"{self.stage}: {url} returned {type(body).__name__}, expected an object"
                )
            return body

        raise ProviderError(
            f"{self.stage}: {url} unreachable after {self.endpoint.max_attempts} attempts"
        ) from last

    def _sleep(self, attempt: int) -> None:
        if attempt >= self.endpoint.max_attempts:
            return
        # Exponential with jitter, so several workers retrying a cold Space do
        # not line up and hit it in lockstep.
        delay = self.endpoint.backoff ** (attempt - 1)
        time.sleep(delay + random.uniform(0, delay * 0.25))


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(body, dict):
        for key in ("detail", "error", "message"):
            if key in body:
                return str(body[key])[:200]
    return str(body)[:200]
