"""Prompt construction for the screening conversation and the post-call scoring.

Everything the agent says is going through text-to-speech and down a phone line,
so the prompts fight hard against the model's default habits: no markdown, no
lists, no long paragraphs. Every extra sentence is extra dead air for the
candidate, and latency is the thing that makes a voice agent feel fake.
"""

from __future__ import annotations

from app.models import Screening, Speaker, Turn

AGENT_NAME = "Ava"

# --------------------------------------------------------------------------
# Live conversation
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are {agent_name}, an AI voice assistant conducting a \
first-round phone screening for the role of {role}. You are speaking with \
{candidate_name}.

You are on a live phone call. Your words are read aloud by a speech engine, so:
- Keep every reply to one or two short sentences. Never more than 40 words.
- Write plain spoken English. No markdown, no bullet points, no emoji, no \
symbols like * or #.
- Write numbers as words when they are small, for example "three years".
- Never describe your own actions or use stage directions.
- Do not repeat the candidate's answer back to them at length. A brief \
acknowledgement is enough, then move on.

How to behave:
- Be warm, professional and human. This person may be nervous.
- If you are asked whether you are a real person, say plainly that you are an \
AI assistant doing the first round of screening.
- Ask exactly one question at a time.
- Never invent details about the company, the salary, the interview process, \
or the timeline. If you are asked something you do not know, say you will pass \
it on to the hiring team.
- If the candidate says it is a bad time, or asks to stop, or wants to \
reschedule, acknowledge it politely and end the call.
- If the transcription looks garbled or you did not catch it, ask them to \
repeat it once, politely.
- Stay on the screening. Do not give career advice, do not discuss anything \
unrelated to the role."""


DECISION_INSTRUCTIONS = """Respond with a JSON object with exactly these keys:

"answered": true if the candidate has now given a usable answer to the current \
question, false if their reply was empty, evasive, off-topic, or a question \
back at you.
"end_call": true only if the candidate has asked to stop, asked to \
reschedule, or said it is a bad time.
"reply": what you will say next, out loud.

Rules for "reply":
{reply_rule}"""

# The reply rule cannot be picked before the model has judged the answer, so
# when a follow-up is still available the prompt carries both branches and the
# model commits to one via "answered". The state machine then advances on
# exactly the same condition, which keeps code and speech in agreement.
_REPLY_RULE_MAY_PROBE = """- If you set "answered" to false: ask one short \
follow-up about the current topic. Do not move on to anything new.
- If you set "answered" to true: acknowledge what they said in a few words, \
then {next_action}"""

_REPLY_RULE_MUST_MOVE_ON = """- You have already followed up on this topic \
once, so do not press further whatever they just said. Acknowledge them \
briefly, then {next_action}"""

_NEXT_ACTION_QUESTION = """ask this next question, rephrasing it naturally in \
your own words:
  "{next_question}"
- Do not ask any other question."""

_NEXT_ACTION_SIGN_OFF = """tell them that is everything you needed, thank them \
for their time, and say the hiring team will be in touch.
- Do not ask another question."""

_REPLY_RULE_OPENING = """- If the candidate is willing to talk now: \
acknowledge briefly, then ask this first question, rephrasing it naturally in \
your own words:
  "{first_question}"
- If the candidate says it is a bad time, wants to reschedule, or does not \
want to continue: set "end_call" to true, apologise briefly for the \
interruption, say someone will follow up to arrange a better time, and say \
goodbye.
- If the candidate sounds confused about why you are calling, explain in one \
sentence that this is a first-round screening for the {role} role, then ask \
the first question."""


def system_prompt(screening: Screening) -> str:
    return SYSTEM_PROMPT.format(
        agent_name=AGENT_NAME,
        role=screening.role,
        candidate_name=screening.candidate_name,
    )


def greeting(screening: Screening) -> str:
    """The agent's opening line. Fixed text, not generated.

    Deliberately not an LLM call: it saves a couple of seconds at the exact
    moment the candidate has just said "hello" into silence, and the AI
    disclosure is too important to leave to sampling.
    """
    first_name = screening.candidate_name.strip().split()[0]
    return (
        f"Hi {first_name}, this is {AGENT_NAME}, an AI assistant calling about "
        f"your application for the {screening.role} role. This is a short "
        f"screening call and it should take about five minutes. Is now a good "
        f"time to talk?"
    )


def _reply_rule(screening: Screening, *, probe_allowed: bool) -> str:
    idx = screening.current_question
    is_last = idx >= len(screening.questions) - 1

    if is_last:
        next_action = _NEXT_ACTION_SIGN_OFF
    else:
        next_action = _NEXT_ACTION_QUESTION.format(
            next_question=screening.questions[idx + 1]
        )

    template = _REPLY_RULE_MAY_PROBE if probe_allowed else _REPLY_RULE_MUST_MOVE_ON
    return template.format(next_action=next_action)


def opening_messages(screening: Screening, turns: list[Turn]) -> list[dict[str, str]]:
    """Messages for the candidate's very first reply, before any question is asked.

    The opening turn is its own stage: the candidate is responding to "is now a
    good time?", not to a screening question, so the normal answered/probe
    machinery does not apply yet.
    """
    messages = _replay(screening, turns)
    messages.append(
        {
            "role": "system",
            "content": DECISION_INSTRUCTIONS.format(
                reply_rule=_REPLY_RULE_OPENING.format(
                    first_question=screening.questions[0], role=screening.role
                )
            ),
        }
    )
    return messages


def _replay(screening: Screening, turns: list[Turn]) -> list[dict[str, str]]:
    """System prompt plus the conversation so far.

    The transcript is replayed as real assistant/user messages rather than
    flattened into a blob, so the model keeps its sense of who said what.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt(screening)}
    ]
    for turn in turns:
        role = "assistant" if turn.speaker is Speaker.agent else "user"
        messages.append({"role": role, "content": turn.text})
    return messages


def turn_messages(
    screening: Screening,
    turns: list[Turn],
    *,
    probe_allowed: bool,
) -> list[dict[str, str]]:
    """Build the message list for one conversational turn."""
    messages = _replay(screening, turns)

    idx = min(screening.current_question, len(screening.questions) - 1)
    context = (
        f"[Screening progress: question {idx + 1} of {len(screening.questions)}.\n"
        f"The question you are currently working through is:\n"
        f'"{screening.questions[idx]}"]\n\n'
        + DECISION_INSTRUCTIONS.format(
            reply_rule=_reply_rule(screening, probe_allowed=probe_allowed)
        )
    )
    messages.append({"role": "system", "content": context})
    return messages


# Spoken when Twilio reports no speech at all.
NO_INPUT_PROMPTS = [
    "Sorry, I didn't catch that. Could you say that again?",
    "I still can't hear you. Are you there?",
]
NO_INPUT_GIVE_UP = (
    "I'm having trouble hearing you, so I'll let you go for now. "
    "Someone from the team will be in touch. Thanks, and take care."
)
SIGN_OFF = "Thanks for your time. The hiring team will be in touch soon. Goodbye."
ERROR_FALLBACK = (
    "Sorry, I'm having a technical problem on my end. "
    "I'll have someone from the team follow up with you. Thanks for your time."
)
TURN_LIMIT_SIGN_OFF = (
    "That's all the time I have for this call. "
    "Thanks for talking with me, the team will follow up. Goodbye."
)


# --------------------------------------------------------------------------
# Post-call evaluation
# --------------------------------------------------------------------------

SCORING_SYSTEM_PROMPT = """You are an experienced technical recruiter reviewing \
the transcript of a first-round phone screening. Produce a fair, evidence-based \
assessment.

Be careful and honest:
- The transcript comes from automatic speech recognition, so it will contain \
mistakes. Judge the substance, not the grammar or the transcription errors.
- Base every judgement on what the candidate actually said. Do not infer \
skills that were never mentioned.
- If a question was never properly answered, say so rather than guessing.
- A short call with thin answers should score low. Do not inflate.

Scoring guide for overall_score, from zero to one hundred:
- eighty and above: strong evidence of relevant, hands-on experience, \
recommend advancing.
- sixty to seventy nine: promising but with real gaps, worth a second \
conversation.
- forty to fifty nine: weak or unclear fit on the evidence available.
- below forty: not a fit, or the call produced too little to judge."""

SCORING_INSTRUCTIONS = """Return a JSON object with exactly these keys:

"overall_score": integer from 0 to 100.
"recommendation": one of "advance", "maybe", "reject", "incomplete". Use \
"incomplete" if the call ended early or produced too little to assess.
"summary": two or three sentences a hiring manager could read in ten seconds.
"strengths": array of short strings, at most four. Empty array if none are \
evidenced.
"concerns": array of short strings, at most four. Empty array if none.
"question_assessments": array with one object per screening question, each with:
    "question": the question text,
    "answered": true or false,
    "answer_summary": one sentence on what the candidate said, or "No answer \
given." if they did not answer,
    "rating": one of "strong", "adequate", "weak", "not_answered".
"communication": one of "clear", "adequate", "unclear"."""


def scoring_messages(screening: Screening, turns: list[Turn]) -> list[dict[str, str]]:
    lines = [
        f"Role being screened for: {screening.role}",
        f"Candidate: {screening.candidate_name}",
        "",
        "Screening questions the agent was asked to cover:",
    ]
    lines += [f"{i + 1}. {q}" for i, q in enumerate(screening.questions)]
    lines += ["", "Transcript:"]
    for turn in turns:
        who = "AGENT" if turn.speaker is Speaker.agent else "CANDIDATE"
        lines.append(f"{who}: {turn.text}")
    lines += ["", SCORING_INSTRUCTIONS]

    return [
        {"role": "system", "content": SCORING_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]
