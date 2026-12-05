# Customer Support AI Agent

A full-stack customer support agent, built as a take-home assessment. You can chat with it or call it from the browser. It answers policy questions from its own docs and chains tools to check who you are, read your plan and make account changes. When it isn't confident, it hands over to a human. Every step is visible as it happens, and everything runs on free tiers.

**Stack:** Next.js (Vercel) · FastAPI (Render) · Postgres + pgvector (Neon) · Groq `gpt-oss-120b` / `gpt-oss-20b` + Whisper · local `bge-small` embeddings

## Try it

**https://customer-support-ai-agent-virid.vercel.app**

It runs on free servers, so the first load can take **about a minute** while the backend wakes up. After that it's quick.

Click **Show traces** to see every step, and 📞 **Call** to talk to it (headphones work best).

| Login | PIN | Plan | Good for trying |
|---|---|---|---|
| alice@example.com | 1234 | Pro monthly | refund, cancel, downgrade |
| bob@example.com | 2345 | Free | upgrade |
| carol@example.com | 3456 | Enterprise | contract rules |
| dan@example.com | 4567 | Pro, past due | refused actions |
| erin@example.com | 5678 | Pro annual | prorated refund |
| frank@example.com | 6789 | Pro, expired | reactivation |

**Questions to try**, in this order:

1. *"I'm alice@example.com, PIN 1234. Can I get a refund for my last charge?"* It verifies Alice, checks her plan and billing, and proposes a $96 refund. Reply *"yes"*.
2. *"Do you offer a student discount?"* 20% off Pro, with a citation to the policy.
3. *"Is annual billing cheaper than monthly for Pro?"* $96 per seat per year versus $12 per seat per month.
4. *"How do I export my data?"* The export steps, cited.
5. *"Do you have an Android tablet app?"* The docs don't cover it, so it asks one clarifying question. Add a detail and it opens a ticket for a human. Ask the same question again and it points to that ticket instead of opening another.

Sample tickets: verify as Alice and say "I have ticket ESC-100101" to resume it; Bob's ESC-200201 stays private to Bob.

- **API health:** https://customer-support-ai-agent-r8nh.onrender.com/api/health
- **Loom walkthrough:** not available yet

## Run locally

You need **Python 3.11+**, **Node 20+**, **Docker** and a free **Groq API key** (console.groq.com/keys).

```bash
# 1. Database (Postgres + pgvector)
docker compose up -d db

# 2. Backend: http://localhost:8000
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                  # set GROQ_API_KEY; everything else has working defaults
python -m app.rag.ingest --strategy all   # index the policy docs (downloads a ~70 MB embedding model once)
uvicorn app.main:app --reload --port 8000

# 3. Frontend: http://localhost:3000 (in a second terminal, from the repo root)
cd frontend
cp .env.example .env.local            # points at http://localhost:8000
npm install && npm run dev
```

`OPENROUTER_API_KEY` in `backend/.env` is optional (a third fallback LLM).

**Tests and eval** (no API keys needed):

```bash
docker compose exec db createdb -U postgres support_test   # once, from the repo root
cd backend
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/support_test pytest -q
python -m evals.retrieval_eval
```

---

## Requirements → implementation

| Requirement | Implementation |
|---|---|
| SSE streaming chat with live step status | `POST /api/chat` streams `step`, `trace` and `answer` events. Each step ("Verifying identity", "Searching policies") shows as it starts and ends. |
| Voice: waveform, live transcripts, interruptions | 📞 Call opens a call bar with a live waveform. Speech goes in through Whisper and both sides appear in the chat. Talking over the agent stops it. |
| Observability: traces, latency, tokens, cost | A traces drawer shows every LLM and tool call with latency, tokens, estimated cost and the full prompt. |
| RAG on pgvector with confidence thresholds and verification | Hybrid search with a similarity threshold, then a citation check and an LLM grounding check. A low-confidence or out-of-scope question gets clarified, declined or escalated. |
| Autonomous loop chaining 3+ tools | Identity → tier and contract → tier-specific docs → simulated action, each streamed as a step. |
| Fallbacks: LLM timeouts, rate limits, tool failures | Per-call timeouts, backoff, a backup model, tool retries, circuit breakers and an honest degraded mode. Each failure can be triggered from the drawer. |
| Session memory across chat and voice | Voice is speech-to-text in front of the same chat endpoint, so both share one session. |

**Beyond the brief:**
- Account actions need the customer's explicit "yes".
- Escalation tickets keep the conversation and can be resumed in a later visit; asking the same thing again doesn't open a duplicate.
- An audit log records every action.
- An optional third LLM (OpenRouter free).

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Next.js (Vercel)"]
    UI[Chat + live steps]
    V[Voice call: VAD → WAV<br/>browser TTS + barge-in]
    D[Traces drawer]
  end
  subgraph API["FastAPI (Render)"]
    SSE["/api/chat (SSE)"]
    STT["/api/stt"]
    AG[Agent loop]
    T[Tools + business rules]
    LLM[LLM client<br/>timeout · retry · failover]
    R[Hybrid retriever]
  end
  DB[(Postgres + pgvector)]
  CRM[(Mock CRM)]
  Groq[[Groq: gpt-oss + Whisper]]

  UI --> SSE --> AG
  V --> STT --> Groq
  V -- transcript --> SSE
  AG --> T & LLM
  T --> R --> DB
  T --> CRM
  AG --> DB
  LLM --> Groq
  SSE -- steps / traces / answer --> UI & D
```

**One turn:**
1. **Guard:** check the message for injection and scope, and decide whether the answer needs the policy docs.
2. **Plan ⇄ act:** the model picks a tool, code runs it, and the result streams to the UI. This repeats until the model has an answer.
3. **Verify:** are the citations real, and is every claim supported? If not, retry once, then escalate.
4. **Respond:** send the answer and save it, and speak it if the customer is on a call.

---

## Design decisions

### 1. An explicit state machine, not a framework

```
GUARD ─► PLAN ⇄ ACT ─► VERIFY ─► RESPOND
  │                      ├─ not grounded ─► retry once ─► ESCALATE
  │                      └─ low confidence ─► CLARIFY once ─► ESCALATE
  ├─ out of scope / injection ─► DECLINE
  └─ all LLMs down ─► DEGRADED
```

`backend/app/agent/loop.py` is plain Python. Each phase emits a UI step and a trace span. The safety rules are transitions, not prompt suggestions: forced retrieval, a step budget of 6, one grounding retry, then escalation. It maps 1:1 to LangGraph, where phases are nodes and `return Phase.X` statements are edges. I kept it framework-free so the loop is easy to read and test.

### 2. The model chooses, the code decides

The LLM picks which tool to call. Everything with consequences is enforced in code:

| Tool | Enforced in code |
|---|---|
| `verify_identity` | Email and PIN are read from the customer's own messages, never from model arguments. It locks after 3 failures. |
| `get_account` (tier, contract) | No customer-id argument: it can only read the verified customer. |
| `search_policies` | The tier filter comes from the verified account, not from the model. |
| `execute_action` | Eligibility rules (refund windows, past due, contracts) live in code. It is two-phase: it proposes first and runs only after the customer says yes in a later turn. |
| `get_billing_history`, `escalate_to_human` | Same pattern: they act only on the verified account. |

At worst, prompt injection can make the model *ask* for something the code then refuses.

### 3. RAG and grounding

There are 12 markdown policy docs with front matter (`doc_id`, `tiers`). A section can narrow its tier, e.g. `## Pro annual subscriptions {tiers=pro}`.

| Chunking choice | Why |
|---|---|
| Split on headings | A support question maps to one policy section. Fixed windows split rules in half or mix the Pro and Enterprise rules together. |
| Breadcrumb prefix (`Refund Policy > Pro annual subscriptions`) | Sections say "within 30 days" without saying of what. The breadcrumb restores that in the embedding and in the prompt. |
| Tier tag per chunk | A verified Pro customer never retrieves Enterprise rules. |
| 400-token cap, 60-token overlap, only when needed | Sections here are short, so it rarely triggers. |
| Stable ids (`refund-policy#pro-annual-subscriptions`) | Citations are readable, and the verifier rejects any id that wasn't retrieved. |

**Retrieval** is one SQL query: pgvector cosine plus Postgres full-text search (for exact terms like "SCIM"), merged with Reciprocal Rank Fusion.

**Confidence:** if the best chunk's cosine similarity is below `RETRIEVAL_MIN_SIMILARITY`, nothing is returned, so the model has nothing to paraphrase. Answers then pass a citation check in code and an LLM grounding judge. Before escalating, the agent asks one clarifying question; security and legal issues skip that step.

**Evaluation** (`python -m evals.retrieval_eval`): 24 answerable questions at k=4, comparing heading-based chunks (53) with fixed 120-token windows (31).

| strategy | hit@1 | hit@4 | MRR |
|---|---|---|---|
| heading (default) | 0.83 | 0.96 | 0.90 |
| fixed windows | 0.79 | 0.96 | 0.86 |

Top-1 cosine similarity (heading): answerable questions score from **0.656** (median 0.786); unanswerable ones score up to **0.705** (median 0.565).

Heading chunks find the right section first more often (hit@1 and MRR), which matters because the answer is usually built from the top passage. Both strategies find it somewhere in the top 4 equally often.

The two similarity ranges overlap, so a threshold alone can't separate them. The gate is set to 0.64, just below the lowest answerable score, so no answerable question is blocked. An unanswerable question that scores above it is caught by the grounding check, which is why that second check exists.

### 4. Voice

```
mic → AudioWorklet → energy VAD → WAV → Groq Whisper → same agent → browser speech
```

- **Waveform:** live mic levels in a call bar, which also shows who is talking.
- **Transcripts:** both sides appear in the chat, and you can still type during a call.
- **Interruptions:** a short sound (a cough) only pauses playback. Real speech stops it, and memory keeps only the part the customer actually heard.
- **Also:** about 1.4 s of silence ends a turn. Spoken emails and PINs are normalized. "That's all, bye" or 60 s of silence ends the call.

### 5. Resilience

| Failure | Behaviour | Drawer toggle |
|---|---|---|
| LLM timeout | Per-call timeout (20 s), then fail over to the next model | `llm_timeout` |
| LLM rate limit | Switch from `gpt-oss-120b` to `gpt-oss-20b` at once (Groq limits are per model); back off, honouring `Retry-After`, only if every model is busy | `llm_primary_down` |
| Tool failure | One automatic retry. If it still fails, the agent says so and never guesses | `tool_flaky`, `tool_down` |
| All LLMs down | An honest degraded reply. A verified customer gets a ticket | `llm_all_down` |
| A model failing repeatedly | A circuit breaker skips it for 30 s | |

Failure injection is scoped to the session, so a tester can't break the demo for anyone else. OpenRouter's free router is an optional last fallback.

### 6. Memory and state

- **Session:** chat and voice share one session per visit: the last 16 messages, plus the facts tools established (identity, plan, pending action).
- **Durable records:** escalation tickets store the conversation they came from, so the verified owner can resume one later ("I have ticket ESC-100101"). A repeat question on the same topic points to the open ticket instead of opening another. Executed actions go to an `action_log` table.
- **Demo data:** each visit gets a fresh copy of the demo accounts, so testers can't affect each other.

### 7. Observability

Every turn is a trace: classifier, planning calls, tool calls and the grounding check. Each span has latency, model, tokens, estimated cost and its prompt. Traces stream to the drawer live and are stored in Postgres. The cost shown is what the same traffic would cost at list prices; on the free tiers it's $0.

---

## Trade-offs

| Decision | Instead of | Why |
|---|---|---|
| Hand-written state machine | LangGraph | Transparent and testable, with no extra dependency |
| Verify, then send | Token streaming | Nothing is ever retracted, and live steps cover the wait |
| Business rules in code | LLM reading the docs | Anything that moves money must be deterministic |
| Action replies built from tool results | LLM drafts | Correct by construction, and fewer calls against free-tier limits |
| Cascaded voice | Realtime voice API | Free, and one set of guardrails for both modes. Costs about 1 to 2 s per turn |
| pgvector in Postgres | A vector database | One database. With ~50 chunks, another service adds nothing |
| Local embeddings | An embedding API | No key or quota. Costs about 130 MB of RAM |

---

## How it was verified

- **213 automated tests, no API keys.** They run the real loop, tools, retrieval and Postgres against a scripted fake LLM:
  - the tool chain, forced retrieval, grounding retry and escalation, and out-of-scope and injection handling;
  - failover, outage and tool failures, and memory across chat and voice;
  - every refund and plan rule, confirmations, and ticket ownership.
- **Retrieval eval:** the table above.
- **End to end:**
  - every failure toggle was run against the running stack;
  - a scripted browser run covered chat, the traces drawer and a voice call;
  - voice was also tested by hand with a real mic.
- **Deployment:** the live `/api/health` reports the index size and the LLM providers.

## Limitations and next steps

- The CRM is a mock, and energy-based VAD can mistake laughter for speech. Headphones give the cleanest barge-in.
- Free-tier rate limits cap throughput.
- **Next:** an agent-level eval with a real LLM (scripted conversations scored on tool sequence and outcome), sentence-level streaming with verification, a reranker, and auth, rate limiting and PII redaction in traces.

---

## Deployment

The UI is on Vercel, the API on Render (Docker, `backend/Dockerfile`) and the database on Neon. They use the same variables as `backend/.env.example`, plus `CORS_ORIGINS` set to the UI's URL.

## Project layout

```
backend/app/agent/   loop (state machine), tools, guardrails, prompts, state
backend/app/llm/     LLM client: timeouts, retries, failover, breaker, Whisper
backend/app/rag/     chunker, ingest, hybrid retriever
backend/data/        policy docs, demo customers, sample tickets
backend/evals/       retrieval eval
backend/tests/       213 tests
frontend/components/ chat, call bar, traces drawer
frontend/lib/        SSE client, voice pipeline
docs/LOOM_SCRIPT.md  walkthrough script
```
