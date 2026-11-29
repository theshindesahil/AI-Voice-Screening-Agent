"""The public REST API -- what HireLens (or curl) talks to."""

from __future__ import annotations

import csv
import hmac
import io
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from sqlmodel import Session, select
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.db import get_session
from app.models import (
    Screening,
    ScreeningCreate,
    ScreeningRead,
    ScreeningStatus,
    TurnRead,
)
from app.services import agent, telephony

log = logging.getLogger(__name__)

# auto_error=False so a missing header reaches our own check below.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(_api_key_header)) -> None:
    if not settings.api_key:
        raise HTTPException(
            status_code=503, detail="API_KEY is not set on the server, so the API is disabled"
        )
    # Compare bytes: compare_digest raises TypeError on non-ASCII strings.
    if not hmac.compare_digest((key or "").encode(), settings.api_key.encode()):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key header")


# On the router rather than each route, so a new route cannot forget it.
router = APIRouter(
    prefix="/api/v1", tags=["screenings"], dependencies=[Depends(require_api_key)]
)

def _to_read(session: Session, screening: Screening) -> ScreeningRead:
    turns = agent.load_turns(session, screening)
    return ScreeningRead(
        **screening.model_dump(),
        transcript=[TurnRead.model_validate(t, from_attributes=True) for t in turns],
    )


@router.post("/screenings", response_model=ScreeningRead, status_code=201)
async def create_screening(
    payload: ScreeningCreate,
    session: Session = Depends(get_session),
) -> ScreeningRead:
    """Create a screening and, unless told otherwise, call the candidate."""
    screening = Screening(
        candidate_name=payload.candidate_name,
        candidate_phone=payload.candidate_phone,
        role=payload.role,
        questions=payload.questions,
    )
    session.add(screening)
    session.commit()
    session.refresh(screening)

    if payload.place_call:
        try:
            # Both providers' SDKs are synchronous; keep them off the event loop.
            call_sid = await run_in_threadpool(
                telephony.place_call, screening.id, screening.candidate_phone
            )
            screening.call_sid = call_sid
            screening.status = ScreeningStatus.dialing
        except telephony.TelephonyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 -- provider SDKs raise many shapes
            log.exception("failed to place call for screening %s", screening.id)
            screening.status = ScreeningStatus.failed
            screening.error = str(exc)
            session.add(screening)
            session.commit()
            raise HTTPException(
                status_code=502, detail=f"could not place call: {exc}"
            ) from exc

        session.add(screening)
        session.commit()
        session.refresh(screening)

    return _to_read(session, screening)


@router.get("/screenings", response_model=list[ScreeningRead])
def list_screenings(
    limit: int = Query(default=20, ge=1, le=100),
    status: ScreeningStatus | None = None,
    session: Session = Depends(get_session),
) -> list[ScreeningRead]:
    statement = select(Screening).order_by(Screening.created_at.desc()).limit(limit)  # type: ignore[attr-defined]
    if status is not None:
        statement = statement.where(Screening.status == status)
    return [_to_read(session, s) for s in session.exec(statement).all()]


_CSV_COLUMNS = [
    "id",
    "created_at",
    "candidate_name",
    "candidate_phone",
    "role",
    "status",
    "overall_score",
    "recommendation",
    "summary",
]


@router.get("/screenings/export.csv")
def export_screenings_csv(
    status: ScreeningStatus | None = None,
    session: Session = Depends(get_session),
) -> StreamingResponse:
    """One row per screening -- what a recruitment platform's spreadsheet import wants."""
    statement = select(Screening).order_by(Screening.created_at.desc())  # type: ignore[attr-defined]
    if status is not None:
        statement = statement.where(Screening.status == status)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for screening in session.exec(statement).all():
        writer.writerow(screening.model_dump())

    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=screenings.csv"},
    )


@router.get("/screenings/{screening_id}", response_model=ScreeningRead)
def get_screening(
    screening_id: str,
    session: Session = Depends(get_session),
) -> ScreeningRead:
    screening = session.get(Screening, screening_id)
    if screening is None:
        raise HTTPException(status_code=404, detail="screening not found")
    return _to_read(session, screening)
