"""The conversation brain.

A phone screening cannot be left to free-running chat: the model will happily
wander off, skip questions, or interview the interviewer. So the LLM is asked
for one judgement per turn -- "did they answer, and what do I say next" -- while
this module owns the actual progression through the question list, the
follow-up budget, and when the call ends.

Deliberately free of Twilio: the same code path drives the phone call and the
terminal simulator, so the conversation can be developed and tested without
spending call credit.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlmodel import Session, select

from app.config import settings
from app.models import Screening, ScreeningStatus, Speaker, Turn
from app.services import prompts
from app.services.llm import LLMError, complete_json, is_true

log = logging.getLogger(__name__)

# One follow-up per question. Two makes the call drag and burns trial credit;
# zero makes the agent feel like an IVR menu rather than a conversation.
FOLLOW_UP_BUDGET = 1

# How many times we re-prompt a silent line before giving up on the call.
MAX_NO_INPUT = len(prompts.NO_INPUT_PROMPTS)


# Reasoning tokens can count against the cap, so it has to cover the model's
# thinking as well as the short JSON reply. speakable() limits what is spoken.
TURN_MAX_TOKENS = 512


@dataclass
class Decision:
    """What the agent says next, and whether the call is over."""

    reply: str
    end_call: bool


# --------------------------------------------------------------------------
# Transcript helpers
# --------------------------------------------------------------------------


def load_turns(session: Session, screening: Screening) -> list[Turn]:
    return list(
        session.exec(
            select(Turn).where(Turn.screening_id == screening.id).order_by(Turn.id)
        ).all()
    )


def record_turn(
    session: Session,
    screening: Screening,
    speaker: Speaker,
    text: str,
    *,
    confidence: float | None = None,
) -> Turn:
    turn = Turn(
        screening_id=screening.id,
        speaker=speaker,
        text=text,
        question_index=screening.current_question if screening.opening_done else -1,
        confidence=confidence,
    )
    session.add(turn)
    return turn


_MARKDOWN = re.compile(r"[*_`#>\[\]]")
_WHITESPACE = re.compile(r"\s+")
MAX_SPOKEN_CHARS = 400


def speakable(text: str) -> str:
    """Make model output safe to hand to a text-to-speech engine.

    Stray markdown gets read out as literal "asterisk", and an over-long reply
    is thirty seconds the candidate spends unable to interrupt.
    """
    cleaned = _WHITESPACE.sub(" ", _MARKDOWN.sub("", text or "")).strip()
    if len(cleaned) <= MAX_SPOKEN_CHARS:
        return cleaned
    clipped = cleaned[:MAX_SPOKEN_CHARS]
    cut = max(clipped.rfind(". "), clipped.rfind("? "), clipped.rfind("! "))
    return clipped[: cut + 1].strip() if cut > 80 else clipped.rstrip() + "."


# --------------------------------------------------------------------------
# Conversation
# --------------------------------------------------------------------------


def begin(session: Session, screening: Screening) -> Decision:
    """Open the call. Scripted rather than generated -- see prompts.greeting."""
    screening.status = ScreeningStatus.in_progress
    reply = prompts.greeting(screening)
    record_turn(session, screening, Speaker.agent, reply)
    session.add(screening)
    return Decision(reply=reply, end_call=False)


async def handle_reply(
    session: Session,
    screening: Screening,
    text: str,
    *,
    confidence: float | None = None,
) -> Decision:
    """Process one thing the candidate said and decide what to say back."""
    screening.no_input_streak = 0
    screening.turn_count += 1
    record_turn(session, screening, Speaker.candidate, text, confidence=confidence)

    if screening.turn_count >= settings.max_turns:
        log.info("screening %s hit the turn ceiling", screening.id)
        return _close(session, screening, prompts.TURN_LIMIT_SIGN_OFF)

    turns = load_turns(session, screening)
    opening = not screening.opening_done
    probe_allowed = screening.follow_ups_used < FOLLOW_UP_BUDGET

    messages = (
        prompts.opening_messages(screening, turns)
        if opening
        else prompts.turn_messages(screening, turns, probe_allowed=probe_allowed)
    )

    try:
        result = await complete_json(messages, max_tokens=TURN_MAX_TOKENS)
    except LLMError as exc:
        log.error("screening %s: %s", screening.id, exc)
        return _close(session, screening, prompts.ERROR_FALLBACK, failed=True)

    reply = speakable(str(result.get("reply") or ""))
    if not reply:
        log.warning("screening %s: model produced an empty reply", screening.id)
        return _close(session, screening, prompts.ERROR_FALLBACK, failed=True)

    if is_true(result.get("end_call")):
        return _close(session, screening, reply)

    if opening:
        # The candidate agreed to talk and the reply just asked question one.
        screening.opening_done = True
        screening.follow_ups_used = 0
    else:
        answered = is_true(result.get("answered"))
        if answered or not probe_allowed:
            # Advance on exactly the condition the prompt used to choose
            # between probing and moving on, so speech and state stay in sync.
            if screening.current_question >= len(screening.questions) - 1:
                # The reply was the sign-off; every question has been covered.
                return _close(session, screening, reply)
            screening.current_question += 1
            screening.follow_ups_used = 0
        else:
            screening.follow_ups_used += 1

    record_turn(session, screening, Speaker.agent, reply)
    session.add(screening)
    return Decision(reply=reply, end_call=False)


def handle_no_input(session: Session, screening: Screening) -> Decision:
    """The speech engine heard nothing. Nudge, then give up gracefully."""
    screening.no_input_streak += 1
    if screening.no_input_streak > MAX_NO_INPUT:
        return _close(session, screening, prompts.NO_INPUT_GIVE_UP)

    reply = prompts.NO_INPUT_PROMPTS[screening.no_input_streak - 1]
    record_turn(session, screening, Speaker.agent, reply)
    session.add(screening)
    return Decision(reply=reply, end_call=False)


def _close(
    session: Session,
    screening: Screening,
    reply: str,
    *,
    failed: bool = False,
) -> Decision:
    record_turn(session, screening, Speaker.agent, reply)
    if failed:
        screening.status = ScreeningStatus.failed
        screening.error = screening.error or "agent error during call"
    session.add(screening)
    return Decision(reply=reply, end_call=True)


def mark_ended(session: Session, screening: Screening, status: ScreeningStatus) -> None:
    if screening.status not in (ScreeningStatus.failed,):
        screening.status = status
    screening.ended_at = datetime.now(timezone.utc)
    session.add(screening)
