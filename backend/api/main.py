"""Curanex API app factory. Routes keep the paths the app already calls (/health /chat /upload /models /transcribe)."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import cloud
from api.knowledge.library import LibraryUnavailable
from api.core.config import get_settings
from api.core.logging import access_log, setup_logging
from api.orchestrator.retriever import start_warm_up
from api.routers import admin, alerts, auth, chat, doctor, gym, health, models, mydata, nutrition, records, uploads, voice, wearables


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_warm_up()
    stop = cloud.start_sync() if cloud.enabled() else None
    try:
        yield
    finally:
        if stop:
            stop.set()


def create_app() -> FastAPI:
    s = get_settings()
    setup_logging(s.log_level, s.log_json)
    app = FastAPI(title="Curanex API", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.middleware("http")(access_log)
    for r in (health, chat, uploads, models, voice, alerts, doctor, auth, admin, records, mydata, nutrition, wearables, gym):
        app.include_router(r.router)

    @app.exception_handler(LibraryUnavailable)
    async def library_unavailable(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(cloud.StorageUnavailable)
    async def storage_unavailable(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    return app


app = create_app()
