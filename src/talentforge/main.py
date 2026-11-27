"""FastAPI application entrypoint."""

from fastapi import FastAPI

from talentforge import __version__
from talentforge.api import jobs
from talentforge.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=__version__)

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "app": settings.app_name, "version": __version__}

    app.include_router(jobs.router)

    return app


app = create_app()
