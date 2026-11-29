"""What we send to the LLM provider. The real OpenAI client runs against an
in-process fake server, so no request leaves the machine.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI
from sqlmodel import Session, SQLModel, create_engine

from app.config import Settings, settings
from app.models import Screening, Speaker
from app.services import agent, llm, scoring

DEFAULT_MODEL = "openai/gpt-oss-120b"

# Illustrative sizes: tokens a reasoning model spends thinking before it
# answers, and the size of the answers themselves.
REASONING_TOKENS = {"low": 200, "medium": 600}
TURN_TOKENS = 120
SCORING_TOKENS = 700

TURN = {"answered": True, "end_call": False, "reply": "Thanks. Question one?"}
SCORE = {"overall_score": 82, "recommendation": "advance", "summary": "Good."}


@pytest.fixture
def provider(monkeypatch):
    """A fake provider whose reasoning tokens count against max_tokens.

    Like a real reasoning model, it returns empty content when the cap runs
    out before the answer is written. `provider.requests` records every body.
    """

    fake = SimpleNamespace(requests=[])

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        fake.requests.append(body)
        is_scoring = "technical recruiter" in body["messages"][0]["content"]
        answer, size = (SCORE, SCORING_TOKENS) if is_scoring else (TURN, TURN_TOKENS)
        needed = REASONING_TOKENS[body.get("reasoning_effort", "medium")] + size
        fits = needed <= body["max_tokens"]
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop" if fits else "length",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(answer) if fits else "",
                        },
                    }
                ],
            },
        )

    client = AsyncOpenAI(
        api_key="fake",
        base_url="http://llm.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    monkeypatch.setattr(settings, "llm_api_key", "fake")
    monkeypatch.setattr(settings, "llm_model", DEFAULT_MODEL)
    monkeypatch.setattr(llm, "_client", client)
    return fake


@pytest.fixture
def session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


@pytest.fixture
def screening(session: Session) -> Screening:
    s = Screening(
        candidate_name="Test", candidate_phone="+10000000000", role="R", questions=["Q1?", "Q2?"]
    )
    session.add(s)
    session.commit()
    session.refresh(s)
    return s


def test_default_model_is_one_groq_still_serves(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert Settings(_env_file=None).llm_model == DEFAULT_MODEL

    env_example = Path(__file__).parent.parent / ".env.example"
    assert f"LLM_MODEL={DEFAULT_MODEL}" in env_example.read_text(encoding="utf-8")


async def test_live_turn_leaves_room_for_reasoning_tokens(session, screening, provider):
    agent.begin(session, screening)
    decision = await agent.handle_reply(session, screening, "Yes, now is fine.")
    assert decision.reply == TURN["reply"]
    assert decision.end_call is False


async def test_scoring_leaves_room_for_reasoning_tokens(session, screening, provider):
    agent.record_turn(session, screening, Speaker.candidate, "I built a RAG pipeline.")
    session.commit()
    evaluation = await scoring.score_screening(session, screening)
    assert evaluation is not None, screening.error
    assert evaluation["overall_score"] == 82


@pytest.mark.parametrize("model", [DEFAULT_MODEL, "gpt-oss:120b"])
async def test_gpt_oss_is_asked_for_low_reasoning_effort(provider, monkeypatch, model):
    monkeypatch.setattr(settings, "llm_model", model)
    await llm.complete_json([{"role": "user", "content": "json"}], max_tokens=1000)
    assert provider.requests[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize("model", ["gpt-4o-mini", "llama3.1:8b"])
async def test_other_models_are_not_sent_reasoning_options(provider, monkeypatch, model):
    # Models that do not reason reject the parameter with a 400.
    monkeypatch.setattr(settings, "llm_model", model)
    await llm.complete_json([{"role": "user", "content": "json"}], max_tokens=1000)
    assert set(provider.requests[0]) == {
        "model",
        "messages",
        "response_format",
        "max_tokens",
        "temperature",
    }
