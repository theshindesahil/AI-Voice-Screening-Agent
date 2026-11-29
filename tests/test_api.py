"""End-to-end tests over real HTTP, with Twilio and the LLM stubbed out."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from plivo.utils import signature_v3
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine
from twilio.request_validator import RequestValidator

from app.config import settings
from app.db import get_session
from app.main import app
from app.services import agent

CANDIDATE = {
    "candidate_name": "Sahil Shinde",
    "candidate_phone": "+919876543210",
    "role": "AI/ML Intern",
    "questions": ["Tell me about your background?", "What are you looking for?"],
    "place_call": False,
}


API_KEY = "test-api-key"


@pytest.fixture
def client(monkeypatch):
    # StaticPool keeps every session on the same connection; without it each
    # in-memory checkout would get its own empty database.
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    def override():
        with Session(engine) as session:
            yield session

    # Pin the provider regardless of what the developer's local .env has
    # configured -- these tests assert Twilio-shaped markup and field names.
    monkeypatch.setattr(settings, "telephony_provider", "twilio")
    # Webhooks are signed by the provider in production; there is no signature here.
    monkeypatch.setattr(settings, "validate_webhook_signature", False)
    monkeypatch.setattr(settings, "api_key", API_KEY)
    app.dependency_overrides[get_session] = override
    with TestClient(app, headers={"X-API-Key": API_KEY}) as c:
        yield c
    app.dependency_overrides.clear()


def stub_llm(monkeypatch, reply: str, *, answered: bool = True, end: bool = False):
    async def fake(messages, **kwargs):
        return {"answered": answered, "end_call": end, "reply": reply}

    monkeypatch.setattr(agent, "complete_json", fake)


def test_health_reports_configuration(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "llm_configured" in body and "telephony_configured" in body


def test_create_screening_without_dialling(client):
    response = client.post("/api/v1/screenings", json=CANDIDATE)

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "pending"
    assert body["call_sid"] is None
    assert body["transcript"] == []


def test_phone_number_must_be_e164(client):
    response = client.post(
        "/api/v1/screenings", json={**CANDIDATE, "candidate_phone": "9876543210"}
    )
    assert response.status_code == 422


def test_unknown_screening_is_404(client):
    assert client.get("/api/v1/screenings/nope").status_code == 404


def test_dashboard_serves_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "AI Voice Screening Agent" in response.text


def test_csv_export_contains_created_screening(client):
    client.post("/api/v1/screenings", json=CANDIDATE)

    response = client.get("/api/v1/screenings/export.csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    body = response.text
    assert "candidate_name" in body.splitlines()[0]
    assert "Sahil Shinde" in body


def test_csv_export_path_does_not_collide_with_screening_id_route(client):
    # /screenings/export.csv must not be swallowed by /screenings/{screening_id}.
    response = client.get("/api/v1/screenings/export.csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")


def test_voice_webhook_returns_twiml_that_speaks_and_listens(client):
    screening_id = client.post("/api/v1/screenings", json=CANDIDATE).json()["id"]

    response = client.post(
        f"/webhooks/voice?screening_id={screening_id}",
        data={"CallSid": "CA123", "CallStatus": "in-progress"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    body = response.text
    assert "<Gather" in body and 'input="speech"' in body
    assert "<Say" in body
    assert "Sahil" in body and "AI assistant" in body
    # The call must not hang up while we are still expecting an answer.
    assert "<Hangup" not in body


def test_full_conversation_through_the_webhooks(client, monkeypatch):
    screening_id = client.post("/api/v1/screenings", json=CANDIDATE).json()["id"]
    client.post(
        f"/webhooks/voice?screening_id={screening_id}", data={"CallSid": "CA123"}
    )

    # Candidate agrees to talk -> agent asks question one.
    stub_llm(monkeypatch, "Great. Tell me about your background?")
    first = client.post(
        f"/webhooks/respond?screening_id={screening_id}",
        data={"SpeechResult": "Yes, now works.", "Confidence": "0.94"},
    )
    assert "<Gather" in first.text

    # Answer to question one -> agent asks question two.
    stub_llm(monkeypatch, "Thanks. What are you looking for?")
    client.post(
        f"/webhooks/respond?screening_id={screening_id}",
        data={"SpeechResult": "I built an AI recruitment platform.", "Confidence": "0.9"},
    )

    # Answer to the final question -> agent signs off and hangs up.
    stub_llm(monkeypatch, "That's everything, thanks for your time.")
    last = client.post(
        f"/webhooks/respond?screening_id={screening_id}",
        data={"SpeechResult": "An AI/ML role I can grow in.", "Confidence": "0.9"},
    )
    assert "<Hangup" in last.text
    assert "<Gather" not in last.text

    transcript = client.get(f"/api/v1/screenings/{screening_id}").json()["transcript"]
    speakers = [t["speaker"] for t in transcript]
    assert speakers.count("candidate") == 3
    assert "I built an AI recruitment platform." in [t["text"] for t in transcript]


def test_silent_line_is_re_prompted_not_dropped(client):
    screening_id = client.post("/api/v1/screenings", json=CANDIDATE).json()["id"]
    client.post(f"/webhooks/voice?screening_id={screening_id}", data={"CallSid": "CA1"})

    response = client.post(
        f"/webhooks/respond?screening_id={screening_id}", data={"SpeechResult": ""}
    )

    assert "<Gather" in response.text
    assert "<Hangup" not in response.text


def test_status_webhook_marks_an_unanswered_call(client):
    screening_id = client.post("/api/v1/screenings", json=CANDIDATE).json()["id"]

    response = client.post(
        f"/webhooks/status?screening_id={screening_id}",
        data={"CallStatus": "no-answer", "CallSid": "CA1"},
    )

    assert response.status_code == 204
    assert client.get(f"/api/v1/screenings/{screening_id}").json()["status"] == "no_answer"


def test_unsigned_webhook_is_rejected_when_validation_is_on(client, monkeypatch):
    screening_id = client.post("/api/v1/screenings", json=CANDIDATE).json()["id"]
    monkeypatch.setattr(settings, "validate_webhook_signature", True)
    monkeypatch.setattr(settings, "twilio_auth_token", "secret")

    response = client.post(
        f"/webhooks/voice?screening_id={screening_id}", data={"CallSid": "CA1"}
    )

    assert response.status_code == 403


# --------------------------------------------------------------------------
# Correctly signed webhooks, with validation ON as it is in production. The
# signatures come from the SDKs, computed the way each provider does it.
# --------------------------------------------------------------------------

PUBLIC_URL = "https://demo.ngrok-free.app"


def twilio_headers(url: str, form: dict[str, str], token: str) -> dict[str, str]:
    return {"X-Twilio-Signature": RequestValidator(token).compute_signature(url, form)}


def plivo_headers(url: str, form: dict[str, str], token: str) -> dict[str, str]:
    # V3 signs the URL with its query string, then the sorted POST params, then
    # the nonce.
    nonce = "nonce-123"
    base = signature_v3.construct_post_url(url, dict(form)).decode()
    signature = signature_v3.get_signature_v3(token, base, nonce).decode()
    return {"X-Plivo-Signature-V3": signature, "X-Plivo-Signature-V3-Nonce": nonce}


SIGNED_PROVIDERS = {
    "twilio": (
        twilio_headers,
        {"CallSid": "C1", "CallStatus": "in-progress", "SpeechResult": ""},
        "<Gather",
    ),
    "plivo": (
        plivo_headers,
        {"CallUUID": "C1", "CallStatus": "in-progress", "Speech": ""},
        "<GetInput",
    ),
}


@pytest.fixture(params=SIGNED_PROVIDERS)
def signed_post(request, client, monkeypatch):
    """POST a webhook signed for the provider under test, validation switched on."""
    sign, form, markup = SIGNED_PROVIDERS[request.param]
    screening_id = client.post("/api/v1/screenings", json=CANDIDATE).json()["id"]
    monkeypatch.setattr(settings, "telephony_provider", request.param)
    monkeypatch.setattr(settings, "validate_webhook_signature", True)
    monkeypatch.setattr(settings, "public_base_url", PUBLIC_URL)
    monkeypatch.setattr(settings, "twilio_auth_token", "secret")
    monkeypatch.setattr(settings, "plivo_auth_token", "secret")

    def post(path, *, token="secret", tamper=None):
        url = f"{path}?screening_id={screening_id}"
        headers = sign(PUBLIC_URL + url, form, token)
        # The providers do not know our API key, so these requests carry none.
        client.headers.pop("X-API-Key", None)
        return client.post(url, data={**form, **(tamper or {})}, headers=headers)

    post.markup = markup
    return post


@pytest.mark.parametrize("path", ["/webhooks/voice", "/webhooks/respond"])
def test_correctly_signed_webhook_is_accepted(signed_post, path):
    response = signed_post(path)
    assert response.status_code == 200
    assert signed_post.markup in response.text


def test_correctly_signed_status_webhook_is_accepted(signed_post):
    assert signed_post("/webhooks/status").status_code == 204


@pytest.mark.parametrize("path", ["/webhooks/voice", "/webhooks/respond", "/webhooks/status"])
def test_signature_made_with_the_wrong_token_is_rejected(signed_post, path):
    assert signed_post(path, token="not-the-secret").status_code == 403


def test_form_altered_after_signing_is_rejected(signed_post):
    assert signed_post("/webhooks/voice", tamper={"CallStatus": "completed"}).status_code == 403


# --------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------

API_OPERATIONS = [
    (method.upper(), path.format(screening_id="nope"))
    for path, operations in app.openapi()["paths"].items()
    if path.startswith("/api/")
    for method in operations
]


def test_every_api_operation_is_covered_below():
    assert len(API_OPERATIONS) == 4


@pytest.mark.parametrize("method, path", API_OPERATIONS)
@pytest.mark.parametrize("key", [None, "", "wrong", API_KEY + "x", "ké"])
def test_api_refuses_a_missing_or_wrong_key(client, method, path, key):
    del client.headers["X-API-Key"]
    headers = {} if key is None else {"X-API-Key": key.encode()}
    response = client.request(method, path, json=CANDIDATE, headers=headers)
    assert response.status_code == 401
    assert "X-API-Key" in response.json()["detail"]


@pytest.mark.parametrize("method, path", API_OPERATIONS)
@pytest.mark.parametrize("key", [None, "", API_KEY])
def test_api_refuses_everyone_when_no_key_is_configured(
    client, monkeypatch, method, path, key
):
    monkeypatch.setattr(settings, "api_key", "")
    del client.headers["X-API-Key"]
    headers = {} if key is None else {"X-API-Key": key}
    response = client.request(method, path, json=CANDIDATE, headers=headers)
    assert response.status_code == 503
    assert "API_KEY is not set" in response.json()["detail"]


def test_key_is_not_accepted_in_the_url(client):
    del client.headers["X-API-Key"]
    response = client.get("/api/v1/screenings", params={"X-API-Key": API_KEY})
    assert response.status_code == 401


def test_startup_warns_when_no_key_is_configured(client, monkeypatch, caplog):
    monkeypatch.setattr(settings, "api_key", "")
    with caplog.at_level(logging.WARNING), TestClient(app):
        pass
    assert "API_KEY is not set" in caplog.text


def test_health_and_dashboard_stay_open_and_show_no_candidate_data(client):
    client.post("/api/v1/screenings", json=CANDIDATE)
    del client.headers["X-API-Key"]

    for path in ("/health", "/"):
        response = client.get(path)
        assert response.status_code == 200
        assert CANDIDATE["candidate_name"] not in response.text
        assert CANDIDATE["candidate_phone"] not in response.text
        assert API_KEY not in response.text


def test_dashboard_has_no_plain_link_to_the_protected_api(client):
    # A plain link cannot send the X-API-Key header, so it would always get 401.
    assert 'href="/api/' not in client.get("/").text
