"""Database tables and the request/response shapes of the public API."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field as PydanticField, field_validator
from sqlalchemy import JSON, Column, Text
from sqlmodel import Field, SQLModel


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ScreeningStatus(str, Enum):
    pending = "pending"          # created, call not yet placed
    dialing = "dialing"          # Twilio has accepted the call request
    in_progress = "in_progress"  # candidate picked up, conversation running
    completed = "completed"      # conversation finished and scored
    no_answer = "no_answer"      # rang out, busy, or declined
    failed = "failed"            # something broke


class Speaker(str, Enum):
    agent = "agent"
    candidate = "candidate"


class Turn(SQLModel, table=True):
    """One utterance in the conversation, in order."""

    id: Optional[int] = Field(default=None, primary_key=True)
    screening_id: str = Field(foreign_key="screening.id", index=True)
    speaker: Speaker
    text: str = Field(sa_column=Column(Text))
    # Which screening question this turn belongs to; -1 for greeting/sign-off.
    question_index: int = -1
    # Twilio's confidence in its transcription, when it gives us one.
    confidence: Optional[float] = None
    created_at: datetime = Field(default_factory=_now)


class Screening(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)

    candidate_name: str
    candidate_phone: str
    role: str
    questions: list[str] = Field(default_factory=list, sa_column=Column(JSON))

    status: ScreeningStatus = ScreeningStatus.pending
    call_sid: Optional[str] = Field(default=None, index=True)

    # Conversation cursor. Persisted because Twilio webhooks are stateless --
    # every turn arrives as a fresh HTTP request.
    current_question: int = 0
    follow_ups_used: int = 0
    turn_count: int = 0
    # False until the candidate has responded to the greeting; the opening
    # exchange is its own stage and skips the answered/probe machinery.
    opening_done: bool = False
    # Consecutive turns where the speech engine gave us nothing.
    no_input_streak: int = 0

    # Post-call evaluation
    overall_score: Optional[int] = None
    recommendation: Optional[str] = None
    summary: Optional[str] = Field(default=None, sa_column=Column(Text))
    evaluation: Optional[dict[str, Any]] = Field(default=None, sa_column=Column(JSON))
    # When a worker claimed this screening for scoring -- see scoring.py. Added
    # after the first release, so db.init_db adds it to older databases.
    scoring_started_at: Optional[datetime] = None

    error: Optional[str] = None
    created_at: datetime = Field(default_factory=_now)
    ended_at: Optional[datetime] = None

    # Turns are read through services.agent.load_turns rather than an ORM
    # relationship, so the transcript is always fetched in explicit order.


# --------------------------------------------------------------------------
# API schemas
# --------------------------------------------------------------------------

DEFAULT_QUESTIONS = [
    "Could you walk me through your background and the kind of work you've been doing recently?",
    "What's a project you've built that you're proud of, and what was your specific contribution to it?",
    "Which tools and technologies do you work with day to day, and how would you rate your depth in them?",
    "Tell me about a technical problem that took you a while to solve. How did you get to the bottom of it?",
    "What are you looking for in your next role, and how soon could you start?",
]


class ScreeningCreate(BaseModel):
    candidate_name: str = PydanticField(min_length=1, max_length=120)
    candidate_phone: str = PydanticField(description="E.164 format, e.g. +919876543210")
    role: str = PydanticField(min_length=1, max_length=160)
    questions: list[str] = PydanticField(default_factory=lambda: list(DEFAULT_QUESTIONS))
    # Set false to create the record without dialling -- handy for testing.
    place_call: bool = True

    @field_validator("candidate_phone")
    @classmethod
    def _e164(cls, v: str) -> str:
        v = v.strip().replace(" ", "").replace("-", "")
        if not v.startswith("+") or not v[1:].isdigit() or not 8 <= len(v) <= 16:
            raise ValueError("phone must be E.164, e.g. +919876543210")
        return v

    @field_validator("questions")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        cleaned = [q.strip() for q in v if q and q.strip()]
        if not cleaned:
            raise ValueError("at least one screening question is required")
        return cleaned


class TurnRead(BaseModel):
    speaker: Speaker
    text: str
    question_index: int
    created_at: datetime


class ScreeningRead(BaseModel):
    id: str
    candidate_name: str
    candidate_phone: str
    role: str
    questions: list[str]
    status: ScreeningStatus
    call_sid: Optional[str]
    overall_score: Optional[int]
    recommendation: Optional[str]
    summary: Optional[str]
    evaluation: Optional[dict[str, Any]]
    error: Optional[str]
    created_at: datetime
    ended_at: Optional[datetime]
    transcript: list[TurnRead] = PydanticField(default_factory=list)
