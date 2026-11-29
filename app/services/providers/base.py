"""The telephony provider interface.

Twilio and Plivo disagree on almost everything -- field names (CallSid vs
CallUUID), markup dialect (TwiML vs Plivo XML), and how they sign webhooks.
Everything above this interface (agent.py, routes/webhooks.py) should never
need to know which one is in use. That boundary is what let a card-related
Twilio outage turn into "add a provider" instead of "rewrite the app".

A provider implementation owns exactly three responsibilities: placing a
call, rendering voice markup, and telling the truth about who a webhook
request came from and what it's saying.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass


class TelephonyError(RuntimeError):
    pass


@dataclass(frozen=True)
class InboundTurn:
    """One webhook request from the provider, normalised to a common shape."""

    call_id: str | None
    call_status: str | None  # lower-cased: "completed", "no-answer", "busy", "failed", ...
    speech: str  # empty string if the line was silent
    confidence: float | None


class VoiceProvider(ABC):
    """What routes/webhooks.py and the REST API need from a telephony backend."""

    name: str

    @property
    @abstractmethod
    def configured(self) -> bool:
        """Whether enough credentials are present to actually place a call."""

    @abstractmethod
    def place_call(self, screening_id: str, to_number: str) -> str:
        """Dial the candidate. Returns the provider's call identifier."""

    @abstractmethod
    def greet_and_listen(self, text: str, screening_id: str) -> str:
        """Voice markup: speak `text`, then capture the candidate's reply."""

    @abstractmethod
    def speak_and_hangup(self, text: str) -> str:
        """Voice markup: speak `text`, then end the call."""

    @abstractmethod
    def hangup(self) -> str:
        """Voice markup: end the call immediately, no speech."""

    @abstractmethod
    def parse_turn(self, form: dict[str, str]) -> InboundTurn:
        """Extract call id / status / speech / confidence from a webhook body."""

    @abstractmethod
    def verify_webhook(
        self, *, method: str, url: str, form: dict[str, str], headers: Mapping[str, str]
    ) -> bool:
        """Confirm a webhook request actually came from the provider."""
