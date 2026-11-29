"""Thin async wrapper around the LLM provider.

Groq is used by default because on a phone call the model's time-to-response is
the whole game -- anything over roughly two seconds of silence and the caller
starts saying "hello?". Groq serves the OpenAI wire format, so this module works
unchanged against OpenAI by editing LLM_BASE_URL and LLM_MODEL.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import AsyncOpenAI

from app.config import settings

log = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None


class LLMError(RuntimeError):
    pass


def get_client() -> AsyncOpenAI:
    global _client
    if not settings.llm_configured:
        raise LLMError("LLM_API_KEY is not set. Copy .env.example to .env first.")
    if _client is None:
        _client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            # A hung request means dead air on a live call. Fail fast and let
            # the caller fall back to a scripted line.
            timeout=8.0,
            max_retries=1,
        )
    return _client


def is_true(value: Any) -> bool:
    """Read a JSON boolean the model may have written as a string.

    Not bool(value): bool("false") is True. Anything unexpected counts as False,
    so a malformed reply cannot hang up on the candidate or skip a question.
    """
    return value is True or (isinstance(value, str) and value.lower() == "true")


async def complete_json(
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.6,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run a chat completion constrained to JSON and parse the result."""
    client = get_client()
    options: dict[str, Any] = {}
    if "gpt-oss" in settings.llm_model:
        # gpt-oss thinks before it answers, and "low" is the least it can be
        # asked for. Keyed on the model because others reject the parameter.
        options["reasoning_effort"] = "low"
    try:
        response = await client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,  # type: ignore[arg-type]
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            **options,
        )
    except Exception as exc:  # noqa: BLE001 -- surfaced to the caller as LLMError
        raise LLMError(f"LLM request failed: {exc}") from exc

    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise LLMError("LLM returned an empty response")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        log.warning("LLM returned non-JSON content: %r", content[:400])
        raise LLMError("LLM returned malformed JSON") from exc

    if not isinstance(parsed, dict):
        raise LLMError("LLM returned JSON that was not an object")
    return parsed
