# Customer Support Agent

A full-stack customer support agent for a fictional project-management service (Free / Pro / Enterprise plans). It answers by **streaming chat** or **live voice**, grounds policy answers in a **pgvector RAG index**, chains **tools** to verify identity, check the subscription and contract, pull tier-specific docs and take an action, and **escalates** when it isn't confident. Every step is visible live in the UI and in an **observability drawer** (prompts, latency, tokens, estimated cost).

- **Live demo:** `<your Vercel URL>` (the backend runs on a free tier and sleeps when idle, so the first request can take 30 to 60 s)
- **Walkthrough:** `<your Loom URL>`
- **Demo accounts:** see "Demo accounts" in the app header, e.g. `alice@example.com` / PIN `1234` (Pro monthly)

Everything runs on free tiers: Groq (LLM + Whisper), Google AI Studio (fallback LLM), Neon (Postgres + pgvector), Render (API), Vercel (UI). Embeddings run locally.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Next.js (Vercel)"]
    UI[Chat UI + step timeline]
    V[Voice: mic → VAD → WAV<br/>speechSynthesis + barge-in]
    D[Observability drawer]
  end
  subgraph API["FastAPI (Render)"]
    SSE["/api/chat (SSE)"]
    STT["/api/stt"]
    AG[Agent state machine]
    T[Tools + policy layer]
    G[Guardrails]
    LLM[LLM client<br/>retry · failover · breaker]
    R[Hybrid retriever]
  end
  DB[(Postgres + pgvector<br/>chunks · sessions · messages · runs)]
  CRM[(Mock CRM)]
  Groq[[Groq: Llama + Whisper]]
  Gem[[Gemini fallback]]

  UI -- POST, stream events --> SSE --> AG
  V -- utterance WAV --> STT --> Groq
  V -- transcript, mode=voice --> SSE
  AG --> G & T & LLM
  T --> R --> DB
  T --> CRM
  AG --> DB
  LLM --> Groq
  LLM -. failover .-> Gem
  SSE -- step / trace / answer --> UI & D
```

**One agent, two modalities.** Voice is speech-to-text in front of the *same* `/api/chat` endpoint with `mode=voice`. Chat and voice therefore share the tools, guardrails, traces and **session memory**: verify by voice, keep going by typing.

### One turn, end to end

1. `POST /api/chat` opens an SSE stream. The server loads the session (structured state + recent transcript).
2. **GUARD**: regex check for obvious injection, then a small, fast LLM classifies scope, whether the answer needs policy grounding, and injection attempts.
3. **PLAN ⇄ ACT**: the main LLM chooses tools (OpenAI-style function calling); the code runs them through the policy layer. Each call streams a `step` event ("Verifying identity… ✓ verified Alice Moreno").
4. **VERIFY**: the draft answer goes through deterministic citation checks and an LLM grounding judge. If it fails, it is regenerated once with feedback; if it fails again, or retrieval confidence was too low, the turn goes to **ESCALATE**.
5. **RESPOND**: the verified answer is sent with citations, stored in memory, and spoken if in voice mode. Every span (LLM call, tool call, guard) has already been streamed to the drawer.

---

## Agent design

### A hand-written state machine, not a framework

```
GUARD ──out of scope / injection──► DECLINE ─────────────────────────┐
  │                                                                   ▼
  ▼                                                                RESPOND ──► DONE
PLAN ◄──── ACT            (LLM picks tools; code runs them)           ▲
  │  └─tool calls─┘                                                   │
  ├─draft answer──► VERIFY ──grounded────────────────────────────────┤
  │                   ├──ungrounded (1 retry)──► PLAN                 │
  │                   └──still ungrounded / low confidence──► ESCALATE┤
  └─all LLMs down──► DEGRADED ────────────────────────────────────────┘
```

`backend/app/agent/loop.py` is about 300 lines. Every transition is explicit, every phase emits a UI step and a trace span, and the safety behaviour is made of **transitions**, not prompt suggestions:

| Behaviour | How it is enforced |
|---|---|
| Don't answer policy questions from memory | If the classifier says grounding is required and the model drafts an answer without calling `search_policies`, the loop **injects a retrieval call** and replans. |
| Bounded autonomy | Step budget (`MAX_AGENT_STEPS=6`) → escalate. |
| Self-correction | One regeneration with the verifier's feedback, then escalate. |
| Never hang the UI | Any LLM outage → DEGRADED with a canned, honest reply (and a ticket if the customer is verified). |

How this maps to LangGraph, for comparison: each phase is a node, the `return Phase.X` statements are conditional edges, `SessionState` is the checkpointed graph state, and `TurnState` is per-invocation state. I chose the plain version because the assessment is about understanding the loop: here, nothing is hidden behind a framework abstraction, and it costs no extra dependencies.

### "The model chooses, the code decides"

The LLM decides *which* tool to call and with what arguments. **Every precondition and business rule lives in code** (`backend/app/agent/tools.py`):

| Tool | What the model controls | What the code enforces |
|---|---|---|
| `verify_identity(email, pin)` | the credentials it heard | lockout after 3 failures; the PIN is masked in steps and traces |
| `get_account()` | nothing: **no customer id argument** | always reads the *verified* customer, so "look up carol@example.com" can't leak another account |
| `search_policies(query)` | the query | **tier filter comes from verified session state**, not from the model |
| `execute_action(action, target_tier?, confirm?)` | which action | refused until verified and the account is loaded; eligibility rules (14/30-day windows, past-due, Enterprise contracts) computed in code; **two-phase**: the first call only proposes, and `confirm=true` is honoured only in a *later* turn than the proposal, so the model can't self-confirm |
| `escalate_to_human(reason, summary)` | summary | ticket creation |

A refused precondition is returned to the model as data (`{"status": "refused", "reason": ...}`) so it can recover, for example by asking for the PIN. Prompt injection can therefore at worst make the model *ask* for something the code then refuses.

### Memory

- **`SessionState`** (durable, Postgres JSONB): facts established **by tools**, such as verified customer, tier, contract status, pending action, completed actions and tickets. It is injected into the system prompt as trusted facts.
- **Transcript**: the last 16 user/assistant messages. Tool call/result pairs are **not** replayed into later turns: their durable outcomes are already in `SessionState`, which keeps prompts short and avoids stale tool output being re-read as truth.
- Both modes write to the same session (the session id lives in `localStorage`), so reloading the page or switching chat ⇄ voice keeps context.
- On voice **barge-in**, the stored assistant message is rewritten to **only what the customer actually heard** (`"... within 30 days [interrupted by customer]"`), so the next turn's context matches reality.

---

## RAG and grounding

### Corpus

11 markdown policy and guide documents (`backend/data/policies/`) with YAML front matter (`doc_id`, `tiers`, `doc_type`, `effective_date`). Sections can narrow the tier with a heading tag, e.g. `## Pro annual subscriptions {tiers=pro}`.

### Chunking choices

| Choice | Why |
|---|---|
| **Split on the heading hierarchy first** | A policy section is the natural unit of meaning, and a support question almost always maps to one section ("Pro annual refunds"). Fixed windows cut rules in half or merge the Pro and Enterprise rules into one chunk, which is the worst case for a tier-sensitive answer. |
| **Breadcrumb prefix, embedded with the text** (`Refund Policy > Pro annual subscriptions`) | Section bodies say things like "within 30 days" without repeating *what* they apply to. The breadcrumb restores that context in both the embedding and the passage the LLM sees. |
| **Size cap 400 tokens, 60-token overlap, only when needed** | Long sections are packed paragraph by paragraph, then sentence by sentence. In this corpus sections are 20 to 75 tokens, so the cap rarely triggers; overlap only applies to split sections. |
| **Tier metadata per chunk** | Retrieval filters on `tiers && [customer_tier]` once the customer is verified, so a Pro customer never gets the Enterprise refund rule as context. |
| **Stable citation ids** (`refund-policy#pro-annual-subscriptions`) | Human-readable and checkable: the verifier rejects any cited id that wasn't retrieved this turn. |

### Retrieval

Hybrid search in a single SQL query (`backend/app/rag/retriever.py`):
- **Dense**: `bge-small-en-v1.5` (384-d, local ONNX via fastembed) with cosine similarity in pgvector.
- **Lexical**: Postgres full-text search (OR-ed terms, `ts_rank_cd`). This catches exact terms that embeddings blur, such as "SCIM", "net-30" and "2FA".
- **Fusion**: Reciprocal Rank Fusion (k=60). It needs no score calibration between the two lists.
- **Confidence gate**: RRF scores aren't comparable across queries, so the gate uses the **raw cosine similarity of the best chunk**. Below `RETRIEVAL_MIN_SIMILARITY` the tool returns *no passages* ("do not guess: escalate"), so the model has nothing to paraphrase.

### Evaluation

`python -m evals.retrieval_eval` runs 24 answerable questions (gold = an answer phrase that must appear in a retrieved chunk) plus 6 unanswerable ones. It compares heading-aware chunking with a fixed-window baseline, and prints the similarity distributions used to choose the threshold.

> **TODO before submitting:** paste your output here, and set `RETRIEVAL_MIN_SIMILARITY` between the "unanswerable max" and "answerable min" it reports.
>
> | strategy | hit@1 | hit@4 | MRR |
> |---|---|---|---|
> | heading (default) | … | … | … |
> | fixed 120-token windows | … | … | … |

ingested 46 chunks with strategy=heading
ingested 26 chunks with strategy=fixed
24 answerable questions, k=4

strategy     hit@1   hit@4     MRR
heading       0.92    1.00    0.96
fixed         0.79    1.00    0.89

Top-1 cosine similarity (heading strategy)
  answerable:   min 0.650  median 0.786
  unanswerable: max 0.705  median 0.584
  current RETRIEVAL_MIN_SIMILARITY = 0.62
  distributions overlap: the similarity gate alone cannot separate them, which is why the grounding verifier exists as a second check

If the two similarity distributions overlap (they usually do somewhat), that is exactly why there is a second check: the similarity gate catches clearly unrelated questions cheaply, and the grounding verifier catches plausible-sounding but unsupported answers.

### Guardrail layers

| Layer | Catches | Outcome |
|---|---|---|
| Regex injection check | "ignore previous instructions", "reveal your prompt" | blocked before any LLM call |
| LLM classifier (fast model) | out-of-scope, subtle injection, whether grounding is needed | decline with an offer of a human, or continue. If the classifier is down it **fails closed** (grounding required). |
| Forced retrieval | the model answering policy questions from parametric memory | retrieval injected |
| Retrieval similarity gate | questions the corpus doesn't cover ("student discount?") | escalate |
| Citation check (deterministic) | invented or missing citation ids | regenerate once, then escalate |
| Grounding verifier (LLM judge) | claims not supported by passages or tool outputs | regenerate once, then escalate |

---

## Voice

A cascaded pipeline built from explicit parts (`frontend/lib/voice.ts`):

```
mic ─► AudioWorklet (PCM) ─► energy VAD (adaptive noise floor, 300 ms pre-roll)
    ─► 16 kHz WAV ─► /api/stt (Groq Whisper) ─► same agent (mode=voice) ─► speechSynthesis
```

- **Waveform**: a live mic waveform from an `AnalyserNode` (green while the customer speaks), and a synthetic one while the assistant speaks.
- **Live transcripts**: interim captions from the Web Speech API where available (Chrome/Edge), with Whisper as the authoritative transcript. The assistant transcript is highlighted word by word as it is spoken.
- **Interruption handling**: the VAD keeps listening while the agent thinks or speaks, using a **higher threshold and 250 ms minimum** to reject the assistant's own voice.
  - If the customer talks **while the answer is being spoken**, TTS stops and the server is told exactly which part was heard. Memory is rewritten to that part, and the UI strikes through the rest.
  - If the customer talks **while the agent is still thinking**, the fetch is aborted, the server cancels the run, and the run is recorded as `interrupted`.
- The voice prompt asks for 1 to 3 spoken sentences. Citation markers are kept for verification and stripped before speech.

**Trade-off:** a speech-to-speech realtime API (OpenAI Realtime, Gemini Live) would have lower latency and built-in barge-in, but it either isn't free or would bypass the grounding pipeline. The cascaded design keeps one agent with one set of guardrails for both modalities and makes interruption logic visible, at the cost of about 1 to 2 s extra latency per turn. Browser TTS is not part of the page's audio graph, so the browser's echo cancellation doesn't fully apply. **Use headphones** for the most reliable barge-in.

---

## Resilience

| Failure | Behaviour | Demo toggle |
|---|---|---|
| Primary LLM rate-limited (429) / 5xx | exponential backoff with jitter (honours `Retry-After`, capped), then **failover to Gemini**. The UI shows an "LLM fallback" step, and the drawer shows `groq:RateLimited → gemini:ok`. | `llm_primary_down` |
| Primary LLM timeout | per-call timeout (`LLM_TIMEOUT_S`), same failover path | `llm_timeout` |
| Repeatedly failing provider | **circuit breaker** opens after 3 consecutive failures and skips it for 30 s, so a dead provider doesn't add its retry latency to every call | (visible after either toggle) |
| All LLMs down | DEGRADED: honest canned reply, message saved, ticket opened if verified | `llm_all_down` |
| Tool transient failure | one automatic retry ("succeeded on retry" in the step) | `tool_flaky` |
| Tool hard failure | structured error to the model, which tells the customer and offers escalation (never invents a result) | `tool_down` |
| Unexpected server exception | `error` event, so the UI shows a retry button instead of hanging | |
| Backend asleep (free hosting) | UI health-polls and shows "server waking up…"; failed sends offer Retry | |

Failure injection is **per request** (a `ContextVar`), so toggling chaos in one browser doesn't affect anyone else's session. The circuit breaker is process-wide by design.

---

## Observability

Each turn is a trace of spans: `guard.classify`, `llm.plan` ×N, `tool.*`, `guard.grounding`. Each span records latency, provider/model, tokens in/out, estimated cost, fallback attempts, and the full prompt/output (truncated). Spans stream to the drawer as they finish and are stored in the `runs` table, so the drawer survives a reload. Cost uses list prices in `backend/app/llm/pricing.py`. On the free tiers the real cost is $0, and the estimate shows what the same traffic would cost on a paid plan.

---

## Key trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Hand-written state machine | LangGraph / Mastra | Transparency and testability. The README table above maps it 1:1 to a graph. |
| **Verify, then send** the answer | Stream tokens as generated | The answer is grounding-checked *before* the customer sees it, so there's never a retraction. Perceived latency is covered by live step events. Cost: the answer appears all at once. |
| Cascaded voice (VAD → Whisper → agent → TTS) | Realtime speech-to-speech | One agent and one set of guardrails for both modalities, free, explicit barge-in. Cost: higher latency. |
| pgvector in Postgres | Pinecone / Qdrant | One database for vectors, sessions, transcripts and traces, and hybrid search in one SQL query. At this scale (dozens of chunks) a dedicated vector DB adds a service without adding capability. |
| Local embeddings (bge-small) | Embedding API | No key, no quota, deterministic, fast for short queries. Cost: about 130 MB RAM and a bigger image. |
| Policy rules in code, duplicated from docs | Let the LLM read the policy and decide | Money-moving decisions must be deterministic and testable. The docs explain, the code decides. Cost: two places to update. |
| Sliding transcript window (16 msgs) | Summarisation memory | Durable facts live in `SessionState`, so the window only carries conversational context. Summarisation is the next step for long sessions. |
| Mock CRM in memory | Real tables | Enough for a demo. State resets on restart. |

## What I'd do next

- An agent-level eval suite with a real LLM: scripted multi-turn scenarios (refund happy path, past-due refusal, injection attempts) scored on tool sequence and outcome.
- Stream verified answers sentence by sentence (verify each sentence as it completes) to cut voice latency.
- Rerank the top 8 with a cross-encoder, and add a summarisation memory for long sessions.
- Auth on the API, per-session rate limiting, and PII redaction in stored traces.

---

## Running locally

Prerequisites: Python 3.11+, Node 20+, Docker (or any Postgres 15+ with pgvector).

```bash
# 1. Database
docker compose up -d db

# 2. Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add GROQ_API_KEY and GEMINI_API_KEY
python -m app.rag.ingest --strategy all   # downloads the embedding model on first run (~70 MB)
uvicorn app.main:app --reload --port 8000

# 3. Frontend
cd ../frontend
cp .env.example .env.local
npm install && npm run dev      # http://localhost:3000
```

### Tests and evals

```bash
cd backend
createdb support_test   # or any disposable database with pgvector available
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/support_test pytest -q
python -m evals.retrieval_eval
```

The 20 tests need **no API keys**: they run the real agent loop, tools, retrieval and Postgres against a scripted OpenAI-compatible fake (`httpx.MockTransport`) and an offline hash embedder (`EMBED_MODEL=hash`). They cover the multi-step tool chain, forced retrieval, invented-citation regeneration and escalation, verifier rejection, out-of-scope and injection handling, provider failover, total outage, cross-turn memory, the two-phase action confirmation, all refund and plan rules, and tool retry and failure.

## Deploying (free tiers)

1. **Neon**: create a project, then copy the connection string (`postgresql://...sslmode=require`). pgvector is available and the schema is created on startup (`CREATE EXTENSION IF NOT EXISTS vector`).
2. **Render**: New → Web Service → your repo, **Root directory** `backend`, runtime **Docker**, instance type **Free**. Set the env vars from `backend/.env.example` (`DATABASE_URL`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `CORS_ORIGINS=https://<your-app>.vercel.app`). The container re-ingests the policies on every start. Check `https://<api>.onrender.com/api/health`.
3. **Vercel**: import the repo, **Root directory** `frontend`, env `NEXT_PUBLIC_API_URL=https://<api>.onrender.com`. Then add the Vercel URL to `CORS_ORIGINS` on Render.

Free Render services sleep after inactivity: open the app a minute before a demo.

## Project layout

```
backend/
  app/
    main.py              API: SSE chat, STT, sessions, interrupt, runs
    agent/loop.py        the state machine
    agent/tools.py       tools + policy layer (preconditions, business rules, two-phase actions)
    agent/guardrails.py  classifier, citation check, grounding verifier
    agent/prompts.py     all prompts in one place
    agent/state.py       SessionState (durable) / TurnState (per run)
    agent/crm.py         mock customer & billing backend
    llm/client.py        OpenAI-compatible client: timeouts, retries, failover, circuit breaker, Whisper
    rag/chunker.py       heading-aware chunker (+ fixed baseline)
    rag/retriever.py     hybrid pgvector + full-text search with RRF
    memory.py tracing.py chaos.py db.py config.py
  data/policies/*.md     the knowledge base
  data/customers.json    mock customers
  evals/                 retrieval eval + question sets
  tests/                 agent loop and policy tests (no keys needed)
frontend/
  components/SupportApp.tsx        turn orchestration, SSE handling, voice wiring
  components/ObservabilityDrawer.tsx  traces, metrics, failure injection
  lib/voice.ts                     VAD, WAV encoding, TTS with spoken-progress tracking, captions
  lib/api.ts                       SSE client
```
