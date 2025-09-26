"""Entry point for `uvicorn main:app`.

The application is built in `manodhvani.api.app`; this keeps the short command
working. `uvicorn manodhvani.api.app:app` is equivalent.
"""

from manodhvani.api.app import app, run

__all__ = ["app", "run"]

if __name__ == "__main__":
    run()
