"""Scoring runs at most once per screening. These use a file-backed SQLite
database, because the guarantee has to hold between separate connections.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

from app import db, simulator
from app.config import settings
from app.db import get_session
from app.main import app
from app.models import Screening, Speaker, Turn
from app.routes import webhooks
from app.services import agent, scoring
from app.services.llm import LLMError

SCORE = {"overall_score": 82, "recommendation": "advance", "summary": "Good."}


@pytest.fixture
def engine(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False}
    )
    SQLModel.metadata.create_all(engine)
    for module in (db, webhooks, simulator):
        monkeypatch.setattr(module, "engine", engine)
    yield engine
    engine.dispose()


@pytest.fixture
def llm(monkeypatch):
    """Stub the scoring model. Each entry in `llm.outcomes` is returned or raised."""

    class Stub:
        def __init__(self):
            self.calls = 0
            self.outcomes = []

        async def __call__(self, messages, **kwargs):
            self.calls += 1
            await asyncio.sleep(0.05)  # long enough for a rival to get in
            outcome = self.outcomes.pop(0) if self.outcomes else SCORE
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    stub = Stub()
    monkeypatch.setattr(scoring, "complete_json", stub)
    return stub


@pytest.fixture
def post_completed(engine, monkeypatch):
    def override():
        with Session(engine) as session:
            yield session

    monkeypatch.setattr(settings, "telephony_provider", "twilio")
    monkeypatch.setattr(settings, "validate_webhook_signature", False)
    app.dependency_overrides[get_session] = override
    with TestClient(app) as client:
        yield lambda screening_id: client.post(
            f"/webhooks/status?screening_id={screening_id}", data={"CallStatus": "completed"}
        )
    app.dependency_overrides.clear()


def new_screening(engine) -> str:
    with Session(engine) as session:
        screening = Screening(
            candidate_name="T", candidate_phone="+10000000000", role="R", questions=["Q1?"]
        )
        session.add(screening)
        agent.record_turn(session, screening, Speaker.candidate, "Hello.")
        session.commit()
        return screening.id


def load(engine, screening_id: str) -> Screening:
    with Session(engine) as session:
        return session.get(Screening, screening_id)


def test_duplicate_completed_webhook_scores_once(engine, llm, post_completed):
    screening_id = new_screening(engine)
    assert post_completed(screening_id).status_code == 204
    assert post_completed(screening_id).status_code == 204

    assert llm.calls == 1
    assert load(engine, screening_id).overall_score == 82


def test_each_screening_is_still_scored(engine, llm, post_completed):
    for screening_id in (new_screening(engine), new_screening(engine)):
        post_completed(screening_id)
        assert load(engine, screening_id).overall_score == 82
    assert llm.calls == 2


@pytest.mark.parametrize("attempt", range(10))
def test_concurrent_scoring_runs_once(engine, llm, attempt):
    screening_id = new_screening(engine)
    barrier = threading.Barrier(2)
    results = []

    def worker():
        with Session(engine) as session:
            # Both workers read the unscored row before either one claims it.
            screening = session.get(Screening, screening_id)
            barrier.wait()
            results.append(asyncio.run(scoring.score_screening(session, screening)))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert llm.calls == 1
    assert sorted(r is None for r in results) == [False, True]


@pytest.mark.parametrize(
    "failure", [LLMError("provider is down"), RuntimeError("a bug in our own code")]
)
def test_webhook_retry_after_scoring_failed(engine, llm, post_completed, failure):
    screening_id = new_screening(engine)
    llm.outcomes = [failure]

    post_completed(screening_id)
    failed = load(engine, screening_id)
    assert failed.overall_score is None
    assert failed.error == f"scoring failed: {failure}"

    post_completed(screening_id)
    retried = load(engine, screening_id)
    assert llm.calls == 2
    assert retried.overall_score == 82
    assert retried.error is None

    post_completed(screening_id)
    assert llm.calls == 2


def test_claim_left_by_a_crashed_process_expires(engine, llm, post_completed):
    screening_id = new_screening(engine)
    with Session(engine) as session:
        screening = session.get(Screening, screening_id)
        llm.outcomes = [asyncio.CancelledError()]  # killed mid-scoring
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(scoring.score_screening(session, screening))

    post_completed(screening_id)
    assert llm.calls == 1, "the claim is recent, so its owner may still be working"

    with Session(engine) as session:
        screening = session.get(Screening, screening_id)
        screening.scoring_started_at -= scoring.CLAIM_TIMEOUT + timedelta(seconds=1)
        session.add(screening)
        session.commit()

    post_completed(screening_id)
    assert llm.calls == 2
    assert load(engine, screening_id).overall_score == 82


# The columns the first release created, before scoring_started_at existed.
FIRST_RELEASE_SCHEMA = """
CREATE TABLE screening (
    id VARCHAR NOT NULL, candidate_name VARCHAR NOT NULL, candidate_phone VARCHAR NOT NULL,
    role VARCHAR NOT NULL, questions JSON, status VARCHAR(11) NOT NULL, call_sid VARCHAR,
    current_question INTEGER NOT NULL, follow_ups_used INTEGER NOT NULL,
    turn_count INTEGER NOT NULL, opening_done BOOLEAN NOT NULL,
    no_input_streak INTEGER NOT NULL, overall_score INTEGER, recommendation VARCHAR,
    summary TEXT, evaluation JSON, error VARCHAR, created_at DATETIME NOT NULL,
    ended_at DATETIME, PRIMARY KEY (id)
)
"""
FIRST_RELEASE_ROW = """
INSERT INTO screening VALUES (
    :id, 'T', '+10000000000', 'R', '[]', 'completed', NULL, 0, 0, 0, 0, 0, :score,
    NULL, NULL, 'null', NULL, '2026-01-01 00:00:00.000000', NULL
)
"""


@pytest.fixture
def old_engine(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.begin() as connection:
        connection.execute(text(FIRST_RELEASE_SCHEMA))
        Turn.__table__.create(connection)
        connection.execute(text(FIRST_RELEASE_ROW), {"id": "scored", "score": 55})
        connection.execute(text(FIRST_RELEASE_ROW), {"id": "unscored", "score": None})
    monkeypatch.setattr(db, "engine", engine)
    yield engine
    engine.dispose()


def test_existing_database_is_upgraded_in_place(old_engine, llm):
    db.init_db()
    db.init_db()  # every later startup runs it again

    with Session(old_engine) as session:
        rows = {s.id: s for s in session.exec(select(Screening)).all()}
        assert {k: v.overall_score for k, v in rows.items()} == {"scored": 55, "unscored": None}

        # A call scored before the upgrade stays scored. An unscored one can be.
        for screening in rows.values():
            agent.record_turn(session, screening, Speaker.candidate, "Hello.")
        session.commit()
        assert asyncio.run(scoring.score_screening(session, rows["scored"])) is None
        assert asyncio.run(scoring.score_screening(session, rows["unscored"])) is not None
    assert llm.calls == 1


@pytest.mark.parametrize("attempt", range(10))
def test_workers_starting_together_can_all_upgrade_the_database(old_engine, attempt):
    barrier = threading.Barrier(4)
    errors = []

    def start_worker():
        barrier.wait()
        try:
            db.init_db()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=start_worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []


def test_simulator_still_scores(engine, llm, monkeypatch):
    async def turn(messages, **kwargs):
        return {"answered": True, "end_call": False, "reply": "Thanks."}

    monkeypatch.setattr(settings, "llm_api_key", "fake")
    monkeypatch.setattr(agent, "complete_json", turn)
    monkeypatch.setattr(simulator.console, "input", lambda prompt: "An answer.")
    printed = []
    monkeypatch.setattr(simulator, "_print_evaluation", lambda e, _id: printed.append(e))

    asyncio.run(simulator.run("T", "R", ["Q1?"]))

    assert [e["overall_score"] for e in printed] == [82]
    assert llm.calls == 1
