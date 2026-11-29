"""Post-call evaluation: transcript in, structured assessment out.

This is the part a recruitment product actually consumes. It runs after the
call has ended, so unlike the live turns it is not latency-critical and can
afford a larger, more careful generation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlmodel import Session, col, or_, update

from app.models import Screening, ScreeningStatus, Speaker
from app.services import prompts
from app.services.agent import load_turns
from app.services.llm import complete_json, is_true

log = logging.getLogger(__name__)

VALID_RECOMMENDATIONS = {"advance", "maybe", "reject", "incomplete"}
VALID_RATINGS = {"strong", "adequate", "weak", "not_answered"}

SCORING_FAILED = "scoring failed: "

# A claim older than this was left by a process that died mid-scoring. Longer
# than scoring can take: a 30 second request, one retry, and the wait between.
CLAIM_TIMEOUT = timedelta(minutes=5)


async def score_screening(session: Session, screening: Screening) -> dict[str, Any] | None:
    """Evaluate a finished call, at most once, and persist the result.

    Returns None if another caller has scored it or is scoring it now, or if
    scoring failed. After a failure, calling again retries.
    """
    if not _claim(session, screening):
        log.info("screening %s is already scored or being scored", screening.id)
        return None

    try:
        evaluation = await _evaluate(session, screening)
        _persist(session, screening, evaluation)
    except Exception as exc:  # noqa: BLE001 -- any failure must give up the claim
        session.rollback()
        log.exception("scoring failed for screening %s", screening.id)
        screening.error = f"{SCORING_FAILED}{exc}"
        screening.scoring_started_at = None
        session.add(screening)
        session.commit()
        return None
    return evaluation


def _claim(session: Session, screening: Screening) -> bool:
    """Try to become the one caller that scores this screening.

    The check and the write are a single UPDATE, so when two webhooks arrive
    together the database lets only one of them change the row.
    """
    now = datetime.now(timezone.utc)
    result = session.exec(
        update(Screening)
        .where(
            col(Screening.id) == screening.id,
            col(Screening.overall_score).is_(None),
            or_(
                col(Screening.scoring_started_at).is_(None),
                col(Screening.scoring_started_at) < now - CLAIM_TIMEOUT,
            ),
        )
        .values(scoring_started_at=now)
        .execution_options(synchronize_session=False)
    )
    session.commit()
    return result.rowcount == 1


async def _evaluate(session: Session, screening: Screening) -> dict[str, Any]:
    turns = load_turns(session, screening)
    candidate_turns = [t for t in turns if t.speaker is Speaker.candidate]

    if not candidate_turns:
        # Nobody said anything -- there is nothing to judge, and asking the
        # model anyway would invite it to invent an assessment.
        return _empty_evaluation(
            screening, "The candidate did not speak during the call."
        )

    result = await complete_json(
        prompts.scoring_messages(screening, turns),
        max_tokens=2048,  # room for reasoning tokens as well as the JSON
        temperature=0.2,
        timeout=30.0,
    )
    return _normalise(result, screening)


def _persist(session: Session, screening: Screening, evaluation: dict[str, Any]) -> None:
    screening.evaluation = evaluation
    screening.overall_score = evaluation["overall_score"]
    screening.recommendation = evaluation["recommendation"]
    screening.summary = evaluation["summary"]
    if (screening.error or "").startswith(SCORING_FAILED):
        screening.error = None  # an earlier attempt failed, this one did not
    if screening.status is not ScreeningStatus.failed:
        screening.status = ScreeningStatus.completed
    session.add(screening)
    session.commit()


def _empty_evaluation(screening: Screening, reason: str) -> dict[str, Any]:
    return {
        "overall_score": 0,
        "recommendation": "incomplete",
        "summary": reason,
        "strengths": [],
        "concerns": [reason],
        "communication": "unclear",
        "question_assessments": [
            {
                "question": q,
                "answered": False,
                "answer_summary": "No answer given.",
                "rating": "not_answered",
            }
            for q in screening.questions
        ],
    }


def _normalise(raw: dict[str, Any], screening: Screening) -> dict[str, Any]:
    """Coerce model output into the shape the API promises.

    The model is reliable here but not guaranteed, and downstream consumers
    (HireLens) should never have to defend against a missing key or a score of
    "eighty-five".
    """
    score = _as_int(raw.get("overall_score"))
    score = max(0, min(100, score))

    recommendation = str(raw.get("recommendation") or "").strip().lower()
    if recommendation not in VALID_RECOMMENDATIONS:
        recommendation = _recommendation_from_score(score)

    assessments: list[dict[str, Any]] = []
    for item in raw.get("question_assessments") or []:
        if not isinstance(item, dict):
            continue
        rating = str(item.get("rating") or "").strip().lower()
        assessments.append(
            {
                "question": str(item.get("question") or ""),
                "answered": is_true(item.get("answered")),
                "answer_summary": str(item.get("answer_summary") or ""),
                "rating": rating if rating in VALID_RATINGS else "weak",
            }
        )
    if not assessments:
        assessments = _empty_evaluation(screening, "")["question_assessments"]

    communication = str(raw.get("communication") or "").strip().lower()
    if communication not in {"clear", "adequate", "unclear"}:
        communication = "adequate"

    return {
        "overall_score": score,
        "recommendation": recommendation,
        "summary": str(raw.get("summary") or "").strip(),
        "strengths": _as_str_list(raw.get("strengths")),
        "concerns": _as_str_list(raw.get("concerns")),
        "communication": communication,
        "question_assessments": assessments,
    }


def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _as_str_list(value: Any, limit: int = 4) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()][:limit]


def _recommendation_from_score(score: int) -> str:
    if score >= 80:
        return "advance"
    if score >= 60:
        return "maybe"
    return "reject"
