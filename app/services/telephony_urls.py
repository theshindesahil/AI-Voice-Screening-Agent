"""Shared helper for building the public webhook URLs providers call back to."""

from __future__ import annotations

from urllib.parse import urlencode

from app.config import settings


def webhook_url(path: str, **params: str) -> str:
    base = settings.public_base_url.rstrip("/")
    query = f"?{urlencode(params)}" if params else ""
    return f"{base}{path}{query}"
