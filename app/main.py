"""
FastAPI application entrypoint.

Run with: uvicorn app.main:app --host 0.0.0.0 --port 8000
(or via `python -m app.main` for a plain dev run; see docs/DEPLOYMENT.md for
Docker/production invocation with multiple workers - note that with multiple
workers the in-process `VideoEngine` would run once per worker, which is the
wrong topology for shared camera streams; in production, run a single worker
and scale horizontally per-intersection instead, see deployment docs).
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.video_engine import engine

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s)", settings.app_name, settings.environment)
    engine.start()
    yield
    logger.info("Shutting down %s", settings.app_name)
    engine.stop()


app = FastAPI(
    title="TrafficAI - Intelligent Adaptive Traffic Signal Control System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=settings.environment == "development")
