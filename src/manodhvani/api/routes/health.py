"""Liveness and readiness."""

from __future__ import annotations

from fastapi import APIRouter

from manodhvani import __version__, providers
from manodhvani.config import settings
from manodhvani.storage import repository
from manodhvani.storage.schema import utcnow

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    """Liveness. Answers as long as the process is up."""
    return {"status": "healthy", "version": __version__, "timestamp": utcnow().isoformat()}


@router.get("/health/ready")
async def ready() -> dict:
    """Readiness: reports whether the dependencies this API needs are reachable.

    Returns 200 either way with a per-dependency breakdown — a container
    orchestrator wants a signal it can act on, and a human wants to know which
    dependency is the problem.
    """
    mongo_ok = await repository_ping()
    return {
        "status": "ready" if mongo_ok else "degraded",
        "checks": {
            "mongodb": "ok" if mongo_ok else "unreachable",
            "telephony": "configured" if settings.twilio_account_sid else "disabled",
            "public_base_url": "set" if settings.public_base_url else "unset",
        },
        # Which implementation each ML stage is wired to. Read from
        # configuration, so asking does not load a model or open a connection.
        "backends": providers.describe_backends(),
        "timestamp": utcnow().isoformat(),
    }


async def repository_ping() -> bool:
    import asyncio

    # pymongo is synchronous; a ping against an unreachable host blocks for the
    # server-selection timeout, which would stall the event loop.
    return await asyncio.to_thread(repository.ping)
