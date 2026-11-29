"""State-machine tests. The LLM is stubbed, so these run offline and instantly."""

from __future__ import annotations

import pytest
from sqlmodel import Session, SQLModel, create_engine

from app.models import Screening, Speaker
from app.services import agent, prompts, scoring

QUESTIONS = ["Question one?", "Question two?", "Question three?"]


@pytest.fixture
def session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


@pytest.fixture
def screening(session: Session) -> Screening:
    s = Screening(
        candidate_name="Test Candidate",
        candidate_phone="+911234567890",
        role="AI/ML Intern",
        questions=list(QUESTIONS),
    )
    session.add(s)
    session.commit()
    session.refresh(s)
    return s


def stub_llm(monkeypatch, *responses: dict):
    """Queue up the JSON objects the model will 'return', in order."""
    queue = list(responses)

    async def fake(messages, **kwargs):
        return queue.pop(0) if queue else {"answered": True, "reply": "Okay."}

    monkeypatch.setattr(agent, "complete_json", fake)


async def open_call(session, screening, monkeypatch):
    """Greeting plus the candidate agreeing to talk."""
    agent.begin(session, screening)
    stub_llm(monkeypatch, {"answered": True, "reply": "Great. Question one?"})
    return await agent.handle_reply(session, screening, "Yes, now is fine.")


# --------------------------------------------------------------------------


def test_greeting_discloses_ai_and_role(session, screening):
    decision = agent.begin(session, screening)
    assert "AI" in decision.reply
    assert screening.role in decision.reply
    assert not decision.end_call


@pytest.mark.asyncio
async def test_opening_stage_does_not_consume_a_question(
    session, screening, monkeypatch
):
    await open_call(session, screening, monkeypatch)
    # The opening exchange asks question one; the cursor must still point at it.
    assert screening.opening_done is True
    assert screening.current_question == 0
    assert screening.follow_ups_used == 0


@pytest.mark.asyncio
async def test_good_answer_advances_to_next_question(session, screening, monkeypatch):
    await open_call(session, screening, monkeypatch)
    stub_llm(monkeypatch, {"answered": True, "reply": "Thanks. Question two?"})

    await agent.handle_reply(session, screening, "I built a RAG pipeline.")

    assert screening.current_question == 1
    assert screening.follow_ups_used == 0


@pytest.mark.asyncio
async def test_weak_answer_probes_once_then_moves_on(session, screening, monkeypatch):
    await open_call(session, screening, monkeypatch)

    stub_llm(monkeypatch, {"answered": False, "reply": "Could you say more?"})
    await agent.handle_reply(session, screening, "Um, not sure.")
    assert screening.current_question == 0, "probe should stay on the same question"
    assert screening.follow_ups_used == 1

    # Budget is spent, so the next turn advances regardless of the verdict.
    stub_llm(monkeypatch, {"answered": False, "reply": "No problem. Question two?"})
    await agent.handle_reply(session, screening, "Still not sure.")
    assert screening.current_question == 1
    assert screening.follow_ups_used == 0


@pytest.mark.asyncio
async def test_probe_is_not_offered_once_budget_is_spent(
    session, screening, monkeypatch
):
    """The prompt must not invite a follow-up the state machine won't honour."""
    await open_call(session, screening, monkeypatch)
    screening.follow_ups_used = agent.FOLLOW_UP_BUDGET

    turns = agent.load_turns(session, screening)
    rule = prompts.turn_messages(screening, turns, probe_allowed=False)[-1]["content"]
    assert "already followed up" in rule
    assert QUESTIONS[1] in rule


@pytest.mark.asyncio
async def test_last_question_ends_the_call(session, screening, monkeypatch):
    await open_call(session, screening, monkeypatch)
    screening.current_question = len(QUESTIONS) - 1

    stub_llm(monkeypatch, {"answered": True, "reply": "That's everything. Thank you!"})
    decision = await agent.handle_reply(session, screening, "Immediately available.")

    assert decision.end_call is True


@pytest.mark.asyncio
async def test_candidate_asking_to_stop_ends_the_call(session, screening, monkeypatch):
    agent.begin(session, screening)
    stub_llm(
        monkeypatch,
        {"answered": False, "end_call": True, "reply": "No problem, we'll call back."},
    )

    decision = await agent.handle_reply(session, screening, "I'm driving right now.")

    assert decision.end_call is True


# Values other than a real true, or the string "true", must never end a call
# or count as an answer. bool() gets most of these wrong: bool("false") is True.
TRUE_VALUES = [True, "true", "True", "TRUE"]
NOT_TRUE_VALUES = [False, "false", "False", "FALSE", "yes", "", " ", 1, 0, None, [1], {"a": 1}]


@pytest.mark.parametrize("value", TRUE_VALUES)
async def test_end_call_true_ends_the_call(session, screening, monkeypatch, value):
    await open_call(session, screening, monkeypatch)
    stub_llm(monkeypatch, {"answered": False, "end_call": value, "reply": "Goodbye."})
    assert (await agent.handle_reply(session, screening, "Stop.")).end_call is True


@pytest.mark.parametrize("value", NOT_TRUE_VALUES)
async def test_anything_else_keeps_the_call_going(session, screening, monkeypatch, value):
    await open_call(session, screening, monkeypatch)
    stub_llm(monkeypatch, {"answered": True, "end_call": value, "reply": "Question two?"})
    assert (await agent.handle_reply(session, screening, "An answer.")).end_call is False


@pytest.mark.parametrize("value", TRUE_VALUES)
async def test_answered_true_advances(session, screening, monkeypatch, value):
    await open_call(session, screening, monkeypatch)
    stub_llm(monkeypatch, {"answered": value, "end_call": False, "reply": "Question two?"})
    await agent.handle_reply(session, screening, "An answer.")
    assert screening.current_question == 1


@pytest.mark.parametrize("value", NOT_TRUE_VALUES)
async def test_anything_else_is_not_answered(session, screening, monkeypatch, value):
    await open_call(session, screening, monkeypatch)
    stub_llm(monkeypatch, {"answered": value, "end_call": False, "reply": "Say more?"})
    await agent.handle_reply(session, screening, "Um.")
    assert screening.current_question == 0
    assert screening.follow_ups_used == 1


@pytest.mark.parametrize(
    "value, expected", [(v, True) for v in TRUE_VALUES] + [(v, False) for v in NOT_TRUE_VALUES]
)
async def test_scoring_reads_answered_strictly(session, screening, monkeypatch, value, expected):
    async def fake(messages, **kwargs):
        return {"overall_score": 70, "question_assessments": [{"question": "q", "answered": value}]}

    monkeypatch.setattr(scoring, "complete_json", fake)
    agent.record_turn(session, screening, Speaker.candidate, "An answer.")
    evaluation = await scoring.score_screening(session, screening)
    assert evaluation["question_assessments"][0]["answered"] is expected


@pytest.mark.asyncio
async def test_llm_failure_ends_call_gracefully(session, screening, monkeypatch):
    agent.begin(session, screening)

    async def boom(messages, **kwargs):
        raise agent.LLMError("provider is down")

    monkeypatch.setattr(agent, "complete_json", boom)
    decision = await agent.handle_reply(session, screening, "Hello?")

    assert decision.end_call is True
    assert decision.reply == prompts.ERROR_FALLBACK
    assert screening.status.value == "failed"


@pytest.mark.asyncio
async def test_turn_ceiling_stops_a_runaway_call(session, screening, monkeypatch):
    await open_call(session, screening, monkeypatch)
    screening.turn_count = agent.settings.max_turns - 1

    decision = await agent.handle_reply(session, screening, "Still talking.")

    assert decision.end_call is True
    assert decision.reply == prompts.TURN_LIMIT_SIGN_OFF


def test_silence_nudges_twice_then_hangs_up(session, screening):
    agent.begin(session, screening)

    first = agent.handle_no_input(session, screening)
    assert first.end_call is False

    second = agent.handle_no_input(session, screening)
    assert second.end_call is False
    assert first.reply != second.reply, "repeating the same nudge sounds broken"

    third = agent.handle_no_input(session, screening)
    assert third.end_call is True


@pytest.mark.asyncio
async def test_speech_resets_the_silence_counter(session, screening, monkeypatch):
    await open_call(session, screening, monkeypatch)
    agent.handle_no_input(session, screening)
    assert screening.no_input_streak == 1

    stub_llm(monkeypatch, {"answered": True, "reply": "Thanks. Question two?"})
    await agent.handle_reply(session, screening, "Sorry, bad signal.")

    assert screening.no_input_streak == 0


@pytest.mark.asyncio
async def test_transcript_records_both_speakers_in_order(
    session, screening, monkeypatch
):
    await open_call(session, screening, monkeypatch)
    turns = agent.load_turns(session, screening)

    assert [t.speaker for t in turns] == [
        Speaker.agent,
        Speaker.candidate,
        Speaker.agent,
    ]


# --------------------------------------------------------------------------
# Anything spoken has to survive text-to-speech.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, banned",
    [
        ("**Great** answer!", "*"),
        ("Here's a list:\n- one\n- two", "\n"),
        ("Check `main.py` now", "`"),
    ],
)
def test_speakable_strips_characters_tts_would_read_aloud(raw, banned):
    assert banned not in agent.speakable(raw)


def test_speakable_truncates_at_a_sentence_boundary():
    long_reply = ("This is a sentence that keeps going on and on. " * 20).strip()
    spoken = agent.speakable(long_reply)

    assert len(spoken) <= agent.MAX_SPOKEN_CHARS
    assert spoken.endswith(".")
