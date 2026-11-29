"""AI Voice Screening Agent -- application entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.config import settings
from app.db import init_db
from app.routes import api, webhooks
from app.services import telephony

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if not settings.llm_configured:
        log.warning("LLM_API_KEY is not set -- the agent cannot hold a conversation")
    if not settings.api_key:
        log.warning("API_KEY is not set -- every /api/v1 request will be refused")
    if not telephony.configured():
        log.warning(
            "%s is not fully configured -- calls cannot be placed",
            settings.telephony_provider,
        )
    if telephony.configured() and not settings.validate_webhook_signature:
        log.warning("webhook signature validation is OFF -- do not run like this")
    yield


app = FastAPI(
    title="AI Voice Screening Agent",
    description=(
        "Places an outbound phone call to a candidate, conducts an LLM-driven "
        "screening interview over the phone, and returns a transcript with a "
        "structured fit assessment."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(api.router)
app.include_router(webhooks.router)

_DASHBOARD = Path(__file__).parent / "static" / "dashboard.html"


@app.get("/", tags=["meta"], include_in_schema=False)
def dashboard() -> FileResponse:
    """Recruiter-facing view of every screening -- transcript, score, CSV export."""
    return FileResponse(_DASHBOARD)


@app.get("/health", tags=["meta"])
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "llm_configured": settings.llm_configured,
        "telephony_provider": settings.telephony_provider,
        "telephony_configured": telephony.configured(),
        "model": settings.llm_model,
    }
