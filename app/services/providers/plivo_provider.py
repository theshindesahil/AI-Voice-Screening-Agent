"""Plivo implementation of VoiceProvider.

Plivo's trial tier doesn't gate phone-number purchase behind a card the way
Twilio's currently does, which is the whole reason this exists. The wire
protocol is different in almost every particular -- webhook field names
(CallUUID, Speech, SpeechConfidenceScore instead of CallSid, SpeechResult,
Confidence), the markup dialect (Plivo XML's <GetInput> instead of TwiML's
<Gather>), and signature validation (HMAC over url+nonce with a dedicated
nonce header, versus Twilio's HMAC over url+sorted-params). None of that
should leak past this file.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import plivo
from plivo import plivoxml
from plivo.utils import validate_v3_signature

from app.config import settings
from app.services.providers.base import InboundTurn, TelephonyError, VoiceProvider
from app.services.telephony_urls import webhook_url

log = logging.getLogger(__name__)

CALL_TIME_LIMIT = 420
# How long GetInput waits after the caller stops talking before it decides
# they're done -- Plivo's equivalent of Twilio's speechTimeout="auto", except
# Plivo wants a concrete number of seconds rather than "auto".
SPEECH_END_TIMEOUT = 2

# CallStatus values Plivo's hangup_url reports that mean nobody talked.
_UNANSWERED = {"no-answer", "busy", "timeout", "cancel", "canceled", "cancelled"}


class PlivoProvider(VoiceProvider):
    name = "plivo"

    def __init__(self) -> None:
        self._client: plivo.RestClient | None = None

    @property
    def configured(self) -> bool:
        return all(
            [
                settings.plivo_auth_id,
                settings.plivo_auth_token,
                settings.plivo_from_number,
                settings.public_base_url,
            ]
        )

    def _client_or_raise(self) -> plivo.RestClient:
        if not self.configured:
            raise TelephonyError(
                "Plivo is not configured. Set PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN, "
                "PLIVO_FROM_NUMBER and PUBLIC_BASE_URL in .env"
            )
        if self._client is None:
            self._client = plivo.RestClient(settings.plivo_auth_id, settings.plivo_auth_token)
        return self._client

    def place_call(self, screening_id: str, to_number: str) -> str:
        client = self._client_or_raise()
        response = client.calls.create(
            from_=settings.plivo_from_number,
            to_=to_number,
            answer_url=webhook_url("/webhooks/voice", screening_id=screening_id),
            answer_method="POST",
            hangup_url=webhook_url("/webhooks/status", screening_id=screening_id),
            hangup_method="POST",
            time_limit=CALL_TIME_LIMIT,
        )
        call_uuid = response.request_uuid
        log.info("plivo: placed call %s for screening %s", call_uuid, screening_id)
        return call_uuid

    def greet_and_listen(self, text: str, screening_id: str) -> str:
        response = plivoxml.ResponseElement()
        get_input = plivoxml.GetInputElement(
            action=webhook_url("/webhooks/respond", screening_id=screening_id),
            method="POST",
            input_type="speech",
            speech_end_timeout=SPEECH_END_TIMEOUT,
            language=settings.stt_language,
            log=False,  # transcripts already persist in our own database
        )
        get_input.add_speak(text, voice="WOMAN", language=settings.tts_language)
        response.add(get_input)
        # If GetInput times out with no speech at all, Plivo falls through to
        # here rather than posting to the action URL -- so this has to end
        # the call gracefully instead of leaving Plivo to decide.
        response.add_speak(_SILENCE_FALLBACK, voice="WOMAN", language=settings.tts_language)
        response.add(plivoxml.HangupElement())
        return response.to_string()

    def speak_and_hangup(self, text: str) -> str:
        response = plivoxml.ResponseElement()
        response.add_speak(text, voice="WOMAN", language=settings.tts_language)
        response.add(plivoxml.HangupElement())
        return response.to_string()

    def hangup(self) -> str:
        response = plivoxml.ResponseElement()
        response.add(plivoxml.HangupElement())
        return response.to_string()

    def parse_turn(self, form: dict[str, str]) -> InboundTurn:
        status = (form.get("CallStatus") or "").lower() or None
        return InboundTurn(
            call_id=form.get("CallUUID"),
            call_status=status,
            speech=(form.get("Speech") or "").strip(),
            confidence=_as_float(form.get("SpeechConfidenceScore")),
        )

    def verify_webhook(
        self, *, method: str, url: str, form: dict[str, str], headers: Mapping[str, str]
    ) -> bool:
        if not settings.plivo_auth_token:
            return False
        signature = headers.get("X-Plivo-Signature-V3")
        nonce = headers.get("X-Plivo-Signature-V3-Nonce")
        if not signature or not nonce:
            return False
        return validate_v3_signature(
            method=method.upper(),
            uri=url,
            params=dict(form),
            nonce=nonce,
            auth_token=settings.plivo_auth_token,
            v3_signature=signature,
        )


_SILENCE_FALLBACK = (
    "I'm having trouble hearing you, so I'll let you go for now. "
    "Someone from the team will be in touch. Thanks, and take care."
)


def _as_float(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None
