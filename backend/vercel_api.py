"""Same-origin Vercel entry point for the existing FastAPI application."""
from fastapi import FastAPI

from api import cloud
from api.auth import store
from api.main import app as api_app, lifespan

if not (store.postgres_enabled() and store.env_value("RECORDS_KEY") and cloud.enabled()):
    raise RuntimeError("Vercel requires Supabase Postgres, private storage and a stable records key")

app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/api", api_app)
