"""Provider-layer tests: each provider's markup and field parsing in isolation,
plus proof that telephony.py actually dispatches on TELEPHONY_PROVIDER.
"""

from __future__ import annotations

import pytest

from app.config import settings
from app.services import telephony
from app.services.providers.plivo_provider import PlivoProvider
from app.services.providers.twilio_provider import TwilioProvider


@pytest.fixture(autouse=True)
def _public_base_url(monkeypatch):
    monkeypatch.setattr(settings, "public_base_url", "https://demo.ngrok-free.app")


@pytest.fixture(autouse=True)
def _clear_provider_cache():
    telephony._cached_provider.cache_clear()
    yield
    telephony._cached_provider.cache_clear()


# --------------------------------------------------------------------------
# Twilio
# --------------------------------------------------------------------------


def test_twilio_greet_and_listen_is_valid_gather():
    body = TwilioProvider().greet_and_listen("Hello there", "screening-1")
    assert "<Gather" in body and 'input="speech"' in body
    assert "screening_id=screening-1" in body
    assert "Hello there" in body
    assert "<Hangup" not in body


def test_twilio_speak_and_hangup_has_no_gather():
    body = TwilioProvider().speak_and_hangup("Goodbye")
    assert "<Hangup" in body
    assert "<Gather" not in body


def test_twilio_parses_its_own_field_names():
    turn = TwilioProvider().parse_turn(
        {"CallSid": "CA123", "CallStatus": "completed", "SpeechResult": "hi", "Confidence": "0.8"}
    )
    assert turn.call_id == "CA123"
    assert turn.call_status == "completed"
    assert turn.speech == "hi"
    assert turn.confidence == 0.8


def test_twilio_treats_missing_speech_as_silence():
    turn = TwilioProvider().parse_turn({"SpeechResult": ""})
    assert turn.speech == ""


# --------------------------------------------------------------------------
# Plivo
# --------------------------------------------------------------------------


def test_plivo_greet_and_listen_is_valid_getinput():
    body = PlivoProvider().greet_and_listen("Hello there", "screening-1")
    assert "<GetInput" in body and 'inputType="speech"' in body
    assert "screening_id=screening-1" in body
    assert "Hello there" in body
    # A silent GetInput must not leave the call hanging forever.
    assert "<Hangup" in body


def test_plivo_speak_and_hangup_has_no_getinput():
    body = PlivoProvider().speak_and_hangup("Goodbye")
    assert "<Hangup" in body
    assert "<GetInput" not in body


def test_plivo_parses_its_own_field_names():
    turn = PlivoProvider().parse_turn(
        {
            "CallUUID": "abc-123",
            "CallStatus": "completed",
            "Speech": "hi",
            "SpeechConfidenceScore": "0.8",
        }
    )
    assert turn.call_id == "abc-123"
    assert turn.call_status == "completed"
    assert turn.speech == "hi"
    assert turn.confidence == 0.8


def test_plivo_treats_missing_speech_as_silence():
    turn = PlivoProvider().parse_turn({"Speech": ""})
    assert turn.speech == ""


def test_plivo_not_configured_without_credentials(monkeypatch):
    monkeypatch.setattr(settings, "plivo_auth_id", "")
    assert PlivoProvider().configured is False


def test_plivo_configured_with_all_credentials(monkeypatch):
    monkeypatch.setattr(settings, "plivo_auth_id", "MAxxxx")
    monkeypatch.setattr(settings, "plivo_auth_token", "token")
    monkeypatch.setattr(settings, "plivo_from_number", "+15551234567")
    assert PlivoProvider().configured is True


# --------------------------------------------------------------------------
# Facade dispatch -- the whole point of the abstraction
# --------------------------------------------------------------------------


def test_facade_dispatches_to_twilio_by_default(monkeypatch):
    monkeypatch.setattr(settings, "telephony_provider", "twilio")
    body = telephony.greet_and_listen("hi", "s1")
    assert "<Gather" in body


def test_facade_dispatches_to_plivo_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "telephony_provider", "plivo")
    body = telephony.greet_and_listen("hi", "s1")
    assert "<GetInput" in body


def test_facade_rejects_unknown_provider(monkeypatch):
    monkeypatch.setattr(settings, "telephony_provider", "carrier-pigeon")
    with pytest.raises(telephony.TelephonyError):
        telephony.greet_and_listen("hi", "s1")


def test_facade_parse_turn_matches_selected_provider(monkeypatch):
    monkeypatch.setattr(settings, "telephony_provider", "plivo")
    turn = telephony.parse_turn({"Speech": "hello", "CallStatus": "completed"})
    assert turn.speech == "hello"

    monkeypatch.setattr(settings, "telephony_provider", "twilio")
    turn = telephony.parse_turn({"SpeechResult": "hello", "CallStatus": "completed"})
    assert turn.speech == "hello"
