"""Telephony facade: picks a VoiceProvider and exposes it as plain functions.

routes/webhooks.py and routes/api.py call these functions and never import a
provider directly, which is what makes TELEPHONY_PROVIDER a config change
instead of a code change.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

from app.config import settings
from app.services.providers.base import InboundTurn, TelephonyError, VoiceProvider
from app.services.telephony_urls import webhook_url

__all__ = [
    "InboundTurn",
    "TelephonyError",
    "configured",
    "place_call",
    "greet_and_listen",
    "speak_and_hangup",
    "hangup",
    "parse_turn",
    "verify_webhook",
    "webhook_url",
]


def _build_provider(name: str) -> VoiceProvider:
    if name == "twilio":
        from app.services.providers.twilio_provider import TwilioProvider

        return TwilioProvider()
    if name == "plivo":
        from app.services.providers.plivo_provider import PlivoProvider

        return PlivoProvider()
    raise TelephonyError(
        f"Unknown TELEPHONY_PROVIDER {name!r}. Expected 'twilio' or 'plivo'."
    )


@lru_cache
def _cached_provider(name: str) -> VoiceProvider:
    return _build_provider(name)


def _provider() -> VoiceProvider:
    # Cached per provider name (not just once) so tests can flip
    # settings.telephony_provider mid-run and get the other provider's
    # instance without needing to reach into module internals.
    return _cached_provider(settings.telephony_provider.lower())


def configured() -> bool:
    return _provider().configured


def place_call(screening_id: str, to_number: str) -> str:
    return _provider().place_call(screening_id, to_number)


def greet_and_listen(text: str, screening_id: str) -> str:
    return _provider().greet_and_listen(text, screening_id)


def speak_and_hangup(text: str) -> str:
    return _provider().speak_and_hangup(text)


def hangup() -> str:
    return _provider().hangup()


def parse_turn(form: dict[str, str]) -> InboundTurn:
    return _provider().parse_turn(form)


def verify_webhook(
    *, method: str, url: str, form: dict[str, str], headers: Mapping[str, str]
) -> bool:
    return _provider().verify_webhook(method=method, url=url, form=form, headers=headers)
