"""Post-call evaluation: transcript in, structured assessment out.

This is the part a recruitment product actually consumes. It runs after the
call has ended, so unlike the live turns it is not latency-critical and can
afford a larger, more careful generation.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlmodel import Session

from app.models import Screening, ScreeningStatus, Speaker
from app.services import prompts
from app.services.agent import load_turns
from app.services.llm import LLMError, complete_json, is_true

log = logging.getLogger(__name__)

VALID_RECOMMENDATIONS = {"advance", "maybe", "reject", "incomplete"}
VALID_RATINGS = {"strong", "adequate", "weak", "not_answered"}


async def score_screening(session: Session, screening: Screening) -> dict[str, Any] | None:
    """Evaluate a finished call and persist the result. Returns the evaluation."""
    turns = load_turns(session, screening)
    candidate_turns = [t for t in turns if t.speaker is Speaker.candidate]

    if not candidate_turns:
        # Nobody said anything -- there is nothing to judge, and asking the
        # model anyway would invite it to invent an assessment.
        evaluation = _empty_evaluation(
            screening, "The candidate did not speak during the call."
        )
        _persist(session, screening, evaluation)
        return evaluation

    try:
        result = await complete_json(
            prompts.scoring_messages(screening, turns),
            max_tokens=2048,  # room for reasoning tokens as well as the JSON
            temperature=0.2,
            timeout=30.0,
        )
    except LLMError as exc:
        log.error("scoring failed for screening %s: %s", screening.id, exc)
        screening.error = f"scoring failed: {exc}"
        session.add(screening)
        session.commit()
        return None

    evaluation = _normalise(result, screening)
    _persist(session, screening, evaluation)
    return evaluation


def _persist(session: Session, screening: Screening, evaluation: dict[str, Any]) -> None:
    screening.evaluation = evaluation
    screening.overall_score = evaluation["overall_score"]
    screening.recommendation = evaluation["recommendation"]
    screening.summary = evaluation["summary"]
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
