"""FastAPI application factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from deep_research.api.routes import router
from deep_research.config import get_settings
from deep_research.logging import configure_logging


def create_app() -> FastAPI:
    """Build and return the configured FastAPI application."""
    configure_logging()
    settings = get_settings()

    app = FastAPI(
        title="Deep Research Agentic AI",
        description="Fully local deep research agent API.",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(router)
    return app


app = create_app()
