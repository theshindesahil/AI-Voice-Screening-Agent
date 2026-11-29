"""Telephony provider webhooks -- the live call runs through here.

Every turn of the conversation arrives as a separate HTTP request with no
memory of the last one, which is why all conversational state lives in the
database rather than in process memory. This module is provider-agnostic: it
only ever touches the normalised InboundTurn shape from services.telephony,
never a raw Twilio or Plivo field name.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response
from sqlmodel import Session

from app.config import settings
from app.db import engine, get_session
from app.models import Screening, ScreeningStatus
from app.services import agent, telephony
from app.services.scoring import score_screening

log = logging.getLogger(__name__)
router = APIRouter(prefix="/webhooks", tags=["telephony"])

XML = "application/xml"

# Call statuses that mean the conversation never happened. Twilio and Plivo
# use slightly different spellings for the same outcomes.
UNANSWERED = {"no-answer", "busy", "canceled", "cancelled", "timeout", "cancel"}


class _Unverified(Exception):
    """Raised when a webhook fails provider signature verification."""


async def _verified_form(request: Request) -> dict[str, str]:
    """Read the form body and reject anything the provider didn't sign."""
    form = {k: str(v) for k, v in (await request.form()).items()}

    if not settings.validate_webhook_signature:
        return form

    # Rebuild the URL from the configured public base rather than trusting
    # request.url, which behind a tunnel or proxy may not match what the
    # provider signed.
    url = telephony.webhook_url(request.url.path)
    if request.url.query:
        url = f"{url}?{request.url.query}"

    # Pass request.headers itself, not a dict copy: Starlette lower-cases header
    # names, so only its own case-insensitive lookup finds "X-Twilio-Signature".
    if not telephony.verify_webhook(
        method=request.method, url=url, form=form, headers=request.headers
    ):
        log.warning("rejected unverified webhook for %s", url)
        raise _Unverified()
    return form


def _load(session: Session, screening_id: str) -> Screening | None:
    return session.get(Screening, screening_id)


def _xml(body: str) -> Response:
    return Response(content=body, media_type=XML)


@router.post("/voice")
async def voice(
    request: Request,
    screening_id: str,
    session: Session = Depends(get_session),
) -> Response:
    """The candidate picked up. Greet them and start listening."""
    try:
        form = await _verified_form(request)
    except _Unverified:
        return Response(status_code=403)

    screening = _load(session, screening_id)
    if screening is None:
        log.error("voice webhook for unknown screening %s", screening_id)
        return _xml(telephony.hangup())

    turn = telephony.parse_turn(form)
    if turn.call_id:
        screening.call_sid = turn.call_id

    decision = agent.begin(session, screening)
    session.commit()
    return _xml(telephony.greet_and_listen(decision.reply, screening.id))


@router.post("/respond")
async def respond(
    request: Request,
    screening_id: str,
    session: Session = Depends(get_session),
) -> Response:
    """One turn: what the candidate said in, what the agent says next out."""
    try:
        form = await _verified_form(request)
    except _Unverified:
        return Response(status_code=403)

    screening = _load(session, screening_id)
    if screening is None:
        return _xml(telephony.hangup())

    turn = telephony.parse_turn(form)

    if turn.speech:
        decision = await agent.handle_reply(
            session, screening, turn.speech, confidence=turn.confidence
        )
    else:
        # The line was silent -- no speech was captured this turn.
        decision = agent.handle_no_input(session, screening)

    session.commit()

    if decision.end_call:
        return _xml(telephony.speak_and_hangup(decision.reply))
    return _xml(telephony.greet_and_listen(decision.reply, screening.id))


@router.post("/status")
async def status(
    request: Request,
    screening_id: str,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
) -> Response:
    """Call lifecycle events. A finished call triggers scoring."""
    try:
        form = await _verified_form(request)
    except _Unverified:
        return Response(status_code=403)

    screening = _load(session, screening_id)
    if screening is None:
        return Response(status_code=204)

    turn = telephony.parse_turn(form)
    call_status = turn.call_status or ""
    log.info("screening %s call status: %s", screening_id, call_status)

    if call_status in UNANSWERED:
        agent.mark_ended(session, screening, ScreeningStatus.no_answer)
        session.commit()
    elif call_status == "failed":
        screening.error = screening.error or "the telephony provider reported the call failed"
        agent.mark_ended(session, screening, ScreeningStatus.failed)
        session.commit()
    elif call_status == "completed":
        agent.mark_ended(session, screening, ScreeningStatus.completed)
        session.commit()
        # Scoring is a slow LLM call; the provider should not be kept waiting for it.
        background.add_task(_score_later, screening_id)

    return Response(status_code=204)


async def _score_later(screening_id: str) -> None:
    """Score a finished call on a fresh session, after the webhook returned."""
    with Session(engine) as session:
        screening = session.get(Screening, screening_id)
        if screening is None:
            return
        try:
            await score_screening(session, screening)
        except Exception:  # noqa: BLE001 -- background task, must not crash silently
            log.exception("scoring crashed for screening %s", screening_id)
