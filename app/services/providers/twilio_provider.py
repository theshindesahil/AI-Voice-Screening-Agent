"""Twilio implementation of VoiceProvider."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from twilio.request_validator import RequestValidator
from twilio.rest import Client
from twilio.twiml.voice_response import Gather, VoiceResponse

from app.config import settings
from app.services.providers.base import InboundTurn, TelephonyError, VoiceProvider
from app.services.telephony_urls import webhook_url

log = logging.getLogger(__name__)

RING_TIMEOUT = 30
CALL_TIME_LIMIT = 420


class TwilioProvider(VoiceProvider):
    name = "twilio"

    def __init__(self) -> None:
        self._client: Client | None = None

    @property
    def configured(self) -> bool:
        return all(
            [
                settings.twilio_account_sid,
                settings.twilio_auth_token,
                settings.twilio_from_number,
                settings.public_base_url,
            ]
        )

    def _client_or_raise(self) -> Client:
        if not self.configured:
            raise TelephonyError(
                "Twilio is not configured. Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, "
                "TWILIO_FROM_NUMBER and PUBLIC_BASE_URL in .env"
            )
        if self._client is None:
            self._client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
        return self._client

    def place_call(self, screening_id: str, to_number: str) -> str:
        client = self._client_or_raise()
        call = client.calls.create(
            to=to_number,
            from_=settings.twilio_from_number,
            url=webhook_url("/webhooks/voice", screening_id=screening_id),
            method="POST",
            status_callback=webhook_url("/webhooks/status", screening_id=screening_id),
            status_callback_method="POST",
            status_callback_event=["answered", "completed"],
            timeout=RING_TIMEOUT,
            time_limit=CALL_TIME_LIMIT,
        )
        log.info("twilio: placed call %s for screening %s", call.sid, screening_id)
        return call.sid

    def _say(self, target: VoiceResponse | Gather, text: str) -> None:
        target.say(text, voice=settings.tts_voice, language=settings.tts_language)

    def greet_and_listen(self, text: str, screening_id: str) -> str:
        response = VoiceResponse()
        gather = Gather(
            input="speech",
            action=webhook_url("/webhooks/respond", screening_id=screening_id),
            method="POST",
            speech_timeout="auto",
            speech_model="phone_call",
            language=settings.stt_language,
            action_on_empty_result=True,
            profanity_filter=False,
        )
        self._say(gather, text)
        response.append(gather)
        return str(response)

    def speak_and_hangup(self, text: str) -> str:
        response = VoiceResponse()
        self._say(response, text)
        response.hangup()
        return str(response)

    def hangup(self) -> str:
        response = VoiceResponse()
        response.hangup()
        return str(response)

    # Statuses Twilio's status_callback reports that mean nobody talked.
    _UNANSWERED = {"no-answer", "busy", "canceled", "cancelled"}

    def parse_turn(self, form: dict[str, str]) -> InboundTurn:
        status = (form.get("CallStatus") or "").lower() or None
        return InboundTurn(
            call_id=form.get("CallSid"),
            call_status=status,
            speech=(form.get("SpeechResult") or "").strip(),
            confidence=_as_float(form.get("Confidence")),
        )

    def verify_webhook(
        self, *, method: str, url: str, form: dict[str, str], headers: Mapping[str, str]
    ) -> bool:
        if not settings.twilio_auth_token:
            return False
        validator = RequestValidator(settings.twilio_auth_token)
        signature = headers.get("X-Twilio-Signature", "")
        return validator.validate(url, form, signature)


def _as_float(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None
