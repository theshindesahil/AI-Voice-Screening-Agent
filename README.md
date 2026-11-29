# AI Voice Screening Agent

An AI agent that **places a real phone call** to a candidate, conducts a
first-round screening interview by voice, and returns a transcript with a
structured fit assessment over a REST API.

Built as a standalone microservice so a recruitment platform can trigger a
screening with one HTTP call and read back a scored result.

```
POST /api/v1/screenings  →  ☎ candidate's phone rings  →  GET /api/v1/screenings/{id}
                                                            → transcript + score
```

---

## How it works

```
  Recruitment platform
          │  POST /api/v1/screenings
          ▼
  ┌───────────────────┐        outbound call       ┌────────────────┐
  │  FastAPI service  │ ─────────────────────────▶ │ Twilio / Plivo │ ──▶ 📱 Candidate
  └───────────────────┘                            └────────────────┘
          ▲                                               │
          │            webhook per conversational turn     │
          │  ◀────────────────────────────────────────────┘
          │      speech-to-text result  →  voice markup reply
          ▼
  ┌───────────────────┐
  │  Agent            │  state machine: which question, probe or move on,
  │  (state machine)  │  when to end
  └─────────┬─────────┘
            │  one JSON decision per turn
            ▼
  ┌───────────────────┐
  │  LLM (Groq)       │  {"answered": bool, "end_call": bool, "reply": str}
  └───────────────────┘

  call ends → scoring pass over the transcript → persisted assessment
                                                        │
                                                        ▼
                                     dashboard (/) and CSV export read the same data
```

Each turn of the conversation arrives as a **separate stateless HTTP request**
from the telephony provider, so all conversational state lives in the database
rather than in process memory. That is what lets the service handle many
concurrent calls and survive a restart mid-call.

### Two telephony providers, one interface

Twilio and Plivo are both fully implemented behind `services/providers/base.py`'s
`VoiceProvider` interface — different webhook field names (`CallSid` vs
`CallUUID`), different markup dialects (TwiML's `<Gather>` vs Plivo XML's
`<GetInput>`), different signature schemes, all isolated in
`services/providers/twilio_provider.py` and `plivo_provider.py`. `services/telephony.py`
is a thin facade that picks one based on `TELEPHONY_PROVIDER` in `.env` — routes
and the agent never import a provider directly, so switching is a config change,
not a code change. (This exists for a concrete reason: Twilio's trial now gates
phone-number purchase behind a card; Plivo doesn't. `TELEPHONY_PROVIDER=twilio`
still works if that changes.)

### The conversation loop

1. The provider calls the candidate and hits `/webhooks/voice`.
2. The agent greets them — scripted, not generated, so the AI disclosure is
   guaranteed and there is no LLM latency on the very first breath.
3. Speech input is transcribed and posted to `/webhooks/respond`.
4. The LLM returns one JSON decision: *did they answer, and what do I say next.*
5. The state machine advances the question cursor, spends the follow-up budget,
   or ends the call — then replies with voice markup and the loop repeats.
6. On hangup, `/webhooks/status` triggers a scoring pass in the background.

---

## Design decisions worth explaining

**Latency is the whole problem.** On a phone call, anything past roughly two
seconds of silence and the person says "hello? are you there?". So: Groq for
inference speed, a hard `max_tokens` cap, low reasoning effort, and prompts that
forbid rambling — every extra sentence is extra dead air the candidate cannot
interrupt. The default model, `openai/gpt-oss-120b`, reasons before it answers,
so the cap leaves room for those hidden tokens as well as the reply.

**The LLM does not drive the interview.** Left to itself, a chat model skips
questions, interviews the interviewer, and forgets what it already asked. Here
the model makes one judgement per turn while `services/agent.py` owns the
question cursor, the one-follow-up-per-question budget, and the exit
conditions. The model chooses the words; the code chooses the path.

**The prompt and the state machine advance on the same condition.** The reply
instruction can't be chosen *before* the model has judged the answer, or the
two contradict each other — the model gets told to probe and then decides the
question was answered. So when a follow-up is available the prompt carries both
branches and the model commits via `"answered"`; the code advances on that
exact same flag.

**Telephony is isolated, twice over.** `services/agent.py` has no idea any
telephony provider exists, which is why the same conversation code runs the
terminal simulator and a live call on either provider. And `services/telephony.py`
has no idea *which* provider is active — `routes/webhooks.py` only ever touches
the normalised `InboundTurn` shape, never a raw `CallSid` or `CallUUID`.

**Everything spoken is sanitised.** Model output goes through `speakable()`,
which strips markdown — otherwise the caller hears the word "asterisk" — and
truncates at a sentence boundary.

**Webhooks are signature-verified.** The endpoints are publicly reachable
through a tunnel; without validation anyone who guesses the URL can drive the
conversation.

**The API needs a key, and is closed without one.** It returns phone numbers and
transcripts and can place calls. The key check sits on the router, so a new route
cannot forget it, and the dashboard page holds no data until it has the key.

**A call is scored at most once.** Providers can deliver the "completed" webhook
more than once. Before scoring, the worker claims the screening with one
conditional `UPDATE`, so the database picks a single winner even when two webhooks
arrive together. A failed attempt gives the claim up, so a later webhook retries.

**Failure has a voice.** If the LLM times out or returns garbage, the candidate
hears a graceful apology and the call ends cleanly, rather than dead air.

---

## Running it

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env    # then fill in the keys, including API_KEY
```

### Try the conversation with no phone, no Twilio, no cost

Only needs a free Groq API key. Same agent, same state machine, same scoring —
just your keyboard instead of a phone line.

```bash
uv run python -m app.simulator --name "Sahil Shinde" --role "AI/ML Intern"
```

### Run the service

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Dashboard at `http://localhost:8000/` — every screening, transcript and score,
auto-refreshing. It asks for the API key and keeps it in that browser tab only.
Interactive API docs at `http://localhost:8000/docs`.

### Place a real call

Set `TELEPHONY_PROVIDER=plivo` (or `twilio`) in `.env` and fill in that
provider's credentials. Either way, the provider has to reach your machine:

```bash
ngrok http 8000
```

Put the `https://...ngrok-free.app` URL in `.env` as `PUBLIC_BASE_URL`, restart
the server, then:

```bash
curl -X POST http://localhost:8000/api/v1/screenings -H "X-API-Key: YOUR_API_KEY" -H "Content-Type: application/json" -d "{\"candidate_name\":\"Sahil Shinde\",\"candidate_phone\":\"+919876543210\",\"role\":\"AI/ML Intern\"}"
```

The phone rings. Talk to it. Watch it live on the dashboard, or:

```bash
curl -H "X-API-Key: YOUR_API_KEY" http://localhost:8000/api/v1/screenings/<id>
```

> Both providers' trial tiers restrict outbound calls to numbers you've
> verified in their console, and prepend a short trial notice to the call.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/screenings` | Create a screening and call the candidate |
| `GET` | `/api/v1/screenings/{id}` | Transcript, status and assessment |
| `GET` | `/api/v1/screenings` | Recent screenings, filterable by status |
| `GET` | `/api/v1/screenings/export.csv` | CSV export — name, role, score, recommendation |
| `GET` | `/` | Dashboard — transcript and score per screening |
| `GET` | `/health` | Liveness and configuration check |

Every `/api/v1` request needs an `X-API-Key` header matching `API_KEY`, otherwise
it gets a 401. If `API_KEY` is not set, every `/api/v1` request gets a 503. The
webhooks do not use this key because the provider's signature authenticates them.

`POST /api/v1/screenings`
```json
{
  "candidate_name": "Sahil Shinde",
  "candidate_phone": "+919876543210",
  "role": "AI/ML Intern",
  "questions": ["Walk me through your background?"],
  "place_call": true
}
```

`questions` is optional and falls back to a default screening set.
`place_call: false` creates the record without dialling.

The result once the call has ended:

```json
{
  "id": "5f2c...",
  "status": "completed",
  "overall_score": 78,
  "recommendation": "maybe",
  "summary": "Hands-on experience building an LLM-based recruitment tool ...",
  "strengths": ["Built and shipped a RAG pipeline end to end"],
  "concerns": ["No production deployment experience discussed"],
  "communication": "clear",
  "question_assessments": [
    {
      "question": "Walk me through your background?",
      "answered": true,
      "answer_summary": "Final-year student who built an AI recruitment platform.",
      "rating": "strong"
    }
  ],
  "transcript": [
    {"speaker": "agent", "text": "Hi Sahil, this is Ava, an AI assistant ..."},
    {"speaker": "candidate", "text": "Yes, now is a good time."}
  ]
}
```

---

## Tests

```bash
uv run pytest
```

The LLM and both providers are stubbed, so the suite runs offline in a couple
of seconds. It covers the state machine (question progression, follow-up
budget, silence handling, turn ceiling, LLM failure), the HTTP surface (voice
markup shape, a full conversation through the webhooks, signed and forged
webhooks, API key checks, CSV export), and each provider in isolation (markup
shape, field parsing, facade dispatch).

---

## Project layout

```
app/
  main.py                 FastAPI app, startup checks, dashboard route
  config.py               settings from the environment
  models.py               database tables and API schemas
  db.py                   engine and sessions
  static/
    dashboard.html         recruiter-facing view (vanilla JS, no build step)
  routes/
    api.py                the public REST API + CSV export
    webhooks.py           provider-agnostic call webhooks
  services/
    agent.py              conversation state machine
    prompts.py            prompt construction
    llm.py                LLM client
    scoring.py            post-call evaluation
    telephony.py          facade: picks a provider, exposes plain functions
    telephony_urls.py     shared webhook-URL builder
    providers/
      base.py              the VoiceProvider interface + InboundTurn
      twilio_provider.py   TwiML, CallSid/SpeechResult, X-Twilio-Signature
      plivo_provider.py    Plivo XML, CallUUID/Speech, X-Plivo-Signature-V3
  simulator.py            run a screening in the terminal
tests/
```

## Configuration

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | Groq API key |
| `LLM_BASE_URL` / `LLM_MODEL` | Provider endpoint and model (default `openai/gpt-oss-120b`) |
| `API_KEY` | Key callers of `/api/v1` must send as `X-API-Key`; unset disables the API |
| `TELEPHONY_PROVIDER` | `twilio` or `plivo` |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` / `TWILIO_FROM_NUMBER` | Twilio credentials |
| `PLIVO_AUTH_ID` / `PLIVO_AUTH_TOKEN` / `PLIVO_FROM_NUMBER` | Plivo credentials |
| `PUBLIC_BASE_URL` | Public URL the provider posts webhooks to |
| `VALIDATE_WEBHOOK_SIGNATURE` | Reject unsigned webhooks (keep `true`) |
| `MAX_TURNS` | Hard ceiling on conversation length |
| `TTS_VOICE` / `TTS_LANGUAGE` | Speech synthesis voice (Twilio-format; Plivo uses WOMAN/MAN, set in `plivo_provider.py`) |
| `STT_LANGUAGE` | Speech recognition language (`en-IN` by default) |

Groq is used through the OpenAI SDK, so switching to OpenAI is a change of
`LLM_BASE_URL` and `LLM_MODEL` — no code edits.
