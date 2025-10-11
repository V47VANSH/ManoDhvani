"""FastAPI application factory.

Run it with::

    uv run uvicorn manodhvani.api.app:app --port 8000

or via the console script installed by the project, ``manodhvani-api``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from manodhvani import __version__
from manodhvani.api.routes import health, live, reports, telephony, uploads
from manodhvani.config import settings

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare storage on startup and close the connection on the way out.

    Index creation is best-effort: the API is still useful for a live call when
    MongoDB is down, and failing to start would take the telephony routes with
    it. /health/ready reports the real state.
    """
    configure_logging()
    logger.info("Starting ManoDhvani %s", __version__)

    import asyncio

    from manodhvani.storage import repository

    try:
        await asyncio.to_thread(repository.ensure_indexes)
    except Exception:
        logger.warning("Could not reach MongoDB at startup; see /health/ready", exc_info=True)

    from manodhvani import providers

    for stage, info in providers.describe_backends().items():
        logger.info("Stage %s -> %s", stage, info)

    if not settings.twilio_account_sid:
        logger.info("Twilio credentials not set — telephony routes will refuse calls.")
    if not settings.public_base_url:
        logger.info("PUBLIC_BASE_URL not set — Twilio media streaming is unavailable.")

    yield

    # Best effort: the process is going away regardless.
    with suppress(Exception):
        repository.get_client().close()
    with suppress(Exception):
        from manodhvani import providers

        providers.reset()


def create_app() -> FastAPI:
    app = FastAPI(
        title="ManoDhvani",
        version=__version__,
        summary="Turns emergency call audio into a structured incident report.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(uploads.router)
    app.include_router(reports.router)
    app.include_router(live.router)
    app.include_router(telephony.router)
    return app


app = create_app()


def run() -> None:
    """Console-script entry point (``manodhvani-api``)."""
    import uvicorn

    configure_logging()
    uvicorn.run(
        "manodhvani.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    run()
