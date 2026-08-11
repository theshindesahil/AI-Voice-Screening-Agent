"""Run a full screening in the terminal -- same agent, no phone call.

The conversation logic, the state machine and the scoring pass are identical to
a live call; only Twilio is missing. That means prompts can be developed and
regression-tested for free, and only the telephony wiring needs real call
credit to verify.

    python -m app.simulator --name "Sahil Shinde" --role "AI/ML Intern"

Type your answers as the candidate. Press Enter on an empty line to simulate
silence on the line, or type /quit to hang up.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from sqlmodel import Session

from app.config import settings
from app.db import engine, init_db
from app.models import DEFAULT_QUESTIONS, Screening, ScreeningStatus
from app.services import agent
from app.services.scoring import score_screening

console = Console()

RECOMMENDATION_STYLE = {
    "advance": "bold green",
    "maybe": "bold yellow",
    "reject": "bold red",
    "incomplete": "bold red",
}


def _agent_says(text: str) -> None:
    console.print(Panel(text, title="AVA", border_style="cyan", title_align="left"))


async def run(name: str, role: str, questions: list[str]) -> None:
    if not settings.llm_configured:
        console.print(
            "[bold red]LLM_API_KEY is not set.[/] "
            "Copy .env.example to .env and add a Groq key from "
            "https://console.groq.com/keys"
        )
        return

    init_db()
    with Session(engine) as session:
        screening = Screening(
            candidate_name=name,
            candidate_phone="+10000000000",  # simulated, never dialled
            role=role,
            questions=questions,
        )
        session.add(screening)
        session.commit()
        session.refresh(screening)

        console.print(Rule(f"[bold]Simulated screening call[/] · {role}"))
        console.print(
            "[dim]Empty line = silence on the line · /quit = candidate hangs up[/]\n"
        )

        decision = agent.begin(session, screening)
        session.commit()
        _agent_says(decision.reply)

        while True:
            try:
                reply = console.input("[bold green]YOU  [/] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]call dropped[/]")
                break

            if reply == "/quit":
                console.print("[dim]candidate hung up[/]")
                break

            if reply:
                decision = await agent.handle_reply(session, screening, reply)
            else:
                console.print("[dim](silence)[/]")
                decision = agent.handle_no_input(session, screening)

            session.commit()
            _agent_says(decision.reply)

            if decision.end_call:
                console.print("[dim]call ended[/]")
                break

        agent.mark_ended(session, screening, ScreeningStatus.completed)
        session.commit()

        console.print(Rule("[bold]Evaluation[/]"))
        with console.status("scoring the transcript..."):
            evaluation = await score_screening(session, screening)

        if evaluation is None:
            console.print("[red]scoring failed -- see the log above[/]")
            return

        _print_evaluation(evaluation, screening.id)


def _print_evaluation(evaluation: dict, screening_id: str) -> None:
    rec = evaluation["recommendation"]
    console.print(
        f"[bold]Score:[/] {evaluation['overall_score']}/100    "
        f"[bold]Recommendation:[/] "
        f"[{RECOMMENDATION_STYLE.get(rec, 'bold')}]{rec.upper()}[/]"
    )
    console.print(f"\n{evaluation['summary']}\n")

    for label, key, style in (
        ("Strengths", "strengths", "green"),
        ("Concerns", "concerns", "yellow"),
    ):
        items = evaluation.get(key) or []
        if items:
            console.print(f"[bold {style}]{label}[/]")
            for item in items:
                console.print(f"  • {item}")
            console.print()

    console.print("[bold]Per question[/]")
    for i, qa in enumerate(evaluation.get("question_assessments") or [], start=1):
        console.print(f"  [dim]{i}.[/] {qa['question']}")
        console.print(f"     [bold]{qa['rating']}[/] — {qa['answer_summary']}")

    console.print(f"\n[dim]screening id: {screening_id}[/]")
    console.print("[dim]raw evaluation JSON:[/]")
    console.print_json(json.dumps(evaluation))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="Sahil Shinde", help="candidate name")
    parser.add_argument("--role", default="AI/ML Intern", help="role being screened for")
    parser.add_argument(
        "--questions",
        type=int,
        default=len(DEFAULT_QUESTIONS),
        help="how many of the default questions to ask (keeps test runs short)",
    )
    args = parser.parse_args()

    questions = DEFAULT_QUESTIONS[: max(1, args.questions)]
    asyncio.run(run(args.name, args.role, questions))


if __name__ == "__main__":
    main()
