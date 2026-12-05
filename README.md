# Customer Support Agent

A support agent for a made-up project-management service with Free, Pro and Enterprise plans. You can chat with it or call it from the browser. It looks up your account, answers policy questions from its docs, and makes simple account changes like refunds and plan changes. If it isn't sure, it hands you to a human. You can watch every step it takes as it happens.

- **Live demo:** `<your Vercel URL>` (the backend sleeps when idle, so the first message can take about a minute)
- **Walkthrough:** `<your Loom URL>`
- **Test logins:** open **Demo accounts** in the app header, e.g. `alice@example.com` / PIN `1234`

Everything runs on free tiers: Groq for the LLM and speech-to-text, Neon for Postgres + pgvector, Render for the API and Vercel for the UI. Embeddings run locally.

---

## What it does

### Required by the brief

| Requirement | How it's done |
|---|---|
| Streaming chat with live step status | `POST /api/chat` streams Server-Sent Events. Each step ("Verifying identity", "Searching policies"…) appears as it starts and finishes. |
| Voice with waveform, live transcripts and interruptions | 📞 **Call** opens a call bar with a live waveform. Speech goes through Groq Whisper, and replies are spoken by the browser. Talk over the agent and it stops. |
| Observability drawer | **Show traces** lists every LLM and tool call with its latency, tokens, estimated cost and full prompt. |
| RAG with confidence thresholds and verification | Hybrid search over pgvector. Weak matches are thrown away, answers are checked against their sources, and anything unsupported goes to a human. |
| Autonomous loop chaining 3+ tools | Identity → subscription and contract → tier-specific docs → the action, each shown as a live step. |
| Graceful fallbacks | Retries, a backup model, circuit breakers, tool retries, and an honest "I can't reach my AI service" mode. There's a toggle in the drawer for each failure. |
| Memory across chat and voice | Both use the same session. Verify by voice, then keep typing. |

### Our additions

- **Account actions need your yes.** The agent proposes a refund or plan change, and nothing happens until you confirm.
- **Tickets you can come back to.** A ticket keeps the conversation it came from. Quote the ticket number in a later visit and the agent picks up where you left off, but only for the account that owns it.
- **Every test starts clean.** Each visit gets its own copy of the demo accounts, so testers can't break each other's data. Real changes still go into an `action_log` table.
- **Optional third LLM.** OpenRouter's free router is the last fallback if you set its key.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Next.js (Vercel)"]
    UI[Chat + live steps]
    V[Voice call: mic → VAD → WAV<br/>browser TTS + barge-in]
    D[Traces drawer]
  end
  subgraph API["FastAPI (Render)"]
    SSE["/api/chat (SSE)"]
    STT["/api/stt"]
    AG[Agent loop]
    T[Tools + business rules]
    LLM[LLM client<br/>retry · failover · breaker]
    R[Hybrid retriever]
  end
  DB[(Postgres + pgvector)]
  CRM[(Mock CRM)]
  Groq[[Groq: gpt-oss + Whisper]]
  OR[["OpenRouter free (optional)"]]

  UI --> SSE --> AG
  V --> STT --> Groq
  V -- transcript --> SSE
  AG --> T & LLM
  T --> R --> DB
  T --> CRM
  AG --> DB
  LLM --> Groq
  LLM -. failover .-> OR
  SSE -- steps / traces / answer --> UI & D
```

Voice isn't a separate bot. It's speech-to-text in front of the same `/api/chat` endpoint, so chat and voice share the tools, the guardrails, the traces and the memory.

**One turn:**
1. Check the message: injection patterns, scope, and whether the answer needs the policy docs.
2. Loop: the model picks a tool, the code runs it, and the result streams to the UI. Repeat until the model has an answer.
3. Check the answer: are the citations real, and is every claim supported? If not, try once more, then escalate.
4. Send it, save it, and speak it if you're on a call.

---

## The agent loop

It's a small hand-written state machine (`backend/app/agent/loop.py`), not a framework:

```
GUARD ──out of scope / injection──► DECLINE ─────────────────────┐
  │  └──unclear──► CLARIFY (once, then ESCALATE) ────────────────┤
  ▼                                                               ▼
PLAN ◄──► ACT          (model picks tools, code runs them)     RESPOND
  │                                                               ▲
  ├─draft──► VERIFY ──grounded───────────────────────────────────┤
  │            ├──not grounded──► PLAN (once) ──► ESCALATE ──────┤
  │            └──no confident source──► CLARIFY / ESCALATE ─────┤
  └─LLM down──► DEGRADED ────────────────────────────────────────┘
```

I chose a hand-written loop so every decision is visible and testable. In LangGraph terms, each phase is a node and each `return Phase.X` is an edge.

**The model chooses, the code decides.** The model picks which tool to call. Everything that matters is enforced in code:

| Tool | Guarded by code |
|---|---|
| `verify_identity` | Email and PIN are taken from the customer's own messages, never from the model. Locks after 3 failures. |
| `get_account` / `get_billing_history` | No customer-id argument: they always read the verified customer. |
| `search_policies` | The tier filter comes from the verified account, not from the model. |
| `execute_action` | Eligibility rules live in code. The first call only proposes. It runs only after the customer says yes in a later message. |
| `escalate_to_human` | Opens a ticket on the verified account. |

Guards like forced retrieval, the step budget (6) and the grounding retry are transitions in the loop, not suggestions in a prompt.

---

## RAG and grounding

### Corpus and chunking

There are 12 markdown policy docs in `backend/data/policies/`, each with front matter for `doc_id` and `tiers`. A section can narrow the tier, e.g. `## Pro annual subscriptions {tiers=pro}`.

| Choice | Why |
|---|---|
| Split on headings | A support question usually maps to one policy section ("Pro annual refunds"). Fixed windows cut rules in half or mix Pro and Enterprise rules, which is the worst case here. |
| Prefix each chunk with its breadcrumb (`Refund Policy > Pro annual subscriptions`) | Section bodies say "within 30 days" without saying *what* is within 30 days. The breadcrumb puts that back, both in the embedding and in what the LLM reads. |
| Cap at 400 tokens with 60 overlap, only when needed | Sections here are short, so this rarely triggers. |
| Tier tags on every chunk | Once you're verified, search only returns chunks for your plan, so a Pro customer never sees the Enterprise refund rule. |
| Stable ids (`refund-policy#pro-annual-subscriptions`) | Readable citations, and the verifier can reject any id that wasn't actually retrieved. |

### Retrieval and confidence

- **Hybrid search in one SQL query:** pgvector cosine on `bge-small-en-v1.5` embeddings, plus Postgres full-text search for exact terms like "SCIM" or "2FA". The two are merged with Reciprocal Rank Fusion.
- **Threshold:** if the best chunk's cosine similarity is below `RETRIEVAL_MIN_SIMILARITY`, the search returns nothing. The model can't paraphrase what it never got.
- **Verification:** a citation check in code, then a small LLM judge that checks each claim against the passages. The agent retries once, then escalates.
- **Our addition:** before escalating a vague question, the agent asks one clarifying question. Security or legal issues skip that and go straight to a human.

### Evaluation

`python -m evals.retrieval_eval` runs 24 answerable and 6 unanswerable questions, and compares heading-based chunking with a fixed-window baseline. It also prints the similarity ranges used to pick the threshold.

> **TODO:** paste your eval output here.
>
> | strategy | hit@1 | hit@4 | MRR |
> |---|---|---|---|
> | heading (default) | … | … | … |
> | fixed 120-token windows | … | … | … |

---

## Voice

```
mic → AudioWorklet → energy VAD → 16 kHz WAV → Groq Whisper → same agent → browser speech
```

- **Waveform:** a live mic waveform in the call bar, which also shows who is talking and the call time.
- **Transcripts:** both sides appear in the chat as you talk, and you can still type during a call.
- **Interruptions:** a short sound (a cough) only pauses the answer. Real speech stops it, and the agent remembers only the part you actually heard.
- **Turn-taking:** about 1.4 s of silence ends your turn. Half-finished sentences wait briefly for the rest.
- **Our additions:** spoken emails and PINs ("alice at example dot com, one two three four") are understood. "That's all, bye" ends the call, and so do 60 s of silence.

**Trade-off:** a realtime speech-to-speech API would be faster, but it isn't free and would skip the grounding checks. This pipeline adds about 1 to 2 s per turn. Use headphones, so the mic doesn't pick up the agent's own voice.

---

## Resilience

| Failure | What happens | Toggle in drawer |
|---|---|---|
| Main model rate-limited | Backoff, then switch to Groq's smaller model (Groq limits are per model) | `llm_primary_down` |
| Main model times out | Same path | `llm_timeout` |
| All models down | An honest "can't reach my AI service" reply. A verified customer gets a ticket. | `llm_all_down` |
| Tool glitch | One automatic retry | `tool_flaky` |
| Tool down | The agent says so and never guesses. It escalates if policy search is down. | `tool_down` |
| A model keeps failing | A circuit breaker skips it for 30 s | |

Toggles only affect your own session. **Our addition:** with `OPENROUTER_API_KEY` set, OpenRouter's free router is the last fallback.

---

## Memory

- **Required:** one session per visit, shared by chat and voice. It holds the last 16 messages plus the facts tools established (who you are, your plan, any pending action).
- **Our additions:** `tickets` keep the conversation they came from, so you can resume one in a later visit, and `action_log` records every executed action. The demo accounts reset on each visit, the tickets and the log don't.

## Observability

Every turn is a trace: classifier, each planning call, each tool call, and the grounding check. Each span shows latency, model, tokens, estimated cost and its prompt. Traces stream into the drawer live and are saved in Postgres. Cost uses list prices: the free tiers cost $0, so the number shows what this would cost on a paid plan.

---

## Key trade-offs

| Decision | Instead of | Why |
|---|---|---|
| Hand-written state machine | LangGraph | Easy to read and test, and no extra dependency. |
| Check the answer, then send it | Streaming tokens | You never see an answer that later gets taken back. The live steps cover the wait. |
| Business rules in code | Letting the LLM decide from the docs | Anything that moves money has to be deterministic and testable. |
| Replies to account actions built from the tool result | An LLM draft | Correct by construction, and fewer calls against free-tier rate limits. |
| Cascaded voice | A realtime voice API | Free, one set of guardrails for chat and voice. Costs about 1 to 2 s per turn. |
| pgvector in the same Postgres | A vector database | One database for everything. With a few dozen chunks, a separate service adds nothing. |
| Local embeddings | An embedding API | No key and no quota. Costs about 130 MB of RAM. |

## What I'd do next

- An end-to-end eval with a real LLM: scripted conversations scored on tool sequence and outcome.
- Sentence-by-sentence verified streaming, to cut voice latency.
- A reranker, auth and rate limits on the API, and PII redaction in stored traces.

---

## Try it

| Login | PIN | Plan | Try |
|---|---|---|---|
| alice@example.com | 1234 | Pro monthly | refund, cancel, downgrade |
| bob@example.com | 2345 | Free | upgrade to Pro |
| carol@example.com | 3456 | Enterprise | contract rules |
| dan@example.com | 4567 | Pro, past due | what's blocked and why |
| erin@example.com | 5678 | Pro annual | prorated refund |
| frank@example.com | 6789 | Pro, expired | reactivation |

Sample tickets: verify as Alice and say "I have ticket ESC-100101" to resume it. Quote ESC-200201 (Bob's ticket) and you'll get "isn't on your account".

---

## Run locally

You need Python 3.11+, Node 20+ and Docker (or any Postgres with pgvector).

```bash
docker compose up -d db

cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # add GROQ_API_KEY
python -m app.rag.ingest --strategy all
uvicorn app.main:app --reload --port 8000

cd ../frontend
cp .env.example .env.local
npm install && npm run dev        # http://localhost:3000
```

### Tests and eval

```bash
cd backend
createdb support_test
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/support_test pytest -q
python -m evals.retrieval_eval
```

The 212 tests need no API keys. They run the real loop, tools, retrieval and Postgres against a scripted fake LLM and an offline embedder.

---

## Deploy

Do it in this order: database, then API, then UI, then come back to the API for CORS.

### 1. Neon (database)

1. Create a project at neon.com (the free plan is fine).
2. Click **Connect**, leave **Connection pooling off**, and copy the connection string. It ends in `?sslmode=require`. The app has its own connection pool, so it uses the direct connection.
3. That's it. The app creates the pgvector extension and its tables on first start.

### 2. Render (API)

1. **New → Web Service**, connect your GitHub repo.
2. **Root Directory** `backend`, **Language** Docker, **Instance type** Free.
3. **Environment variables:**
   - `DATABASE_URL`: the Neon string
   - `GROQ_API_KEY`: your key
   - `CORS_ORIGINS`: `http://localhost:3000` for now, updated in step 4
   - `OPENROUTER_API_KEY`: optional
4. Under **Advanced**, set the **Health Check Path** to `/api/health`.
5. Deploy. The first build takes a few minutes, because the embedding model is baked into the image. On every start, the container loads the policy docs into the database, then starts the API.
6. **Check:** open `https://<your-api>.onrender.com/api/health`. You should see `"ok": true`, `"chunks"` above 0, and groq `"configured": true`.

### 3. Vercel (UI)

1. **Add New → Project**, import the same repo.
2. **Root Directory** `frontend`. Vercel detects Next.js.
3. **Environment variable:** `NEXT_PUBLIC_API_URL` = `https://<your-api>.onrender.com`, with no trailing slash.
4. Deploy.

### 4. Back to Render: CORS

Set `CORS_ORIGINS` to your Vercel URL, e.g. `https://support-agent.vercel.app`, exactly as the browser shows it, with no trailing slash. To keep local dev working, use `https://support-agent.vercel.app,http://localhost:3000`. Save the change and let Render redeploy.

### Check it works

- Open the Vercel URL. The header says "Not verified", and **Demo accounts** lists the test logins.
- Send `I'm alice@example.com, PIN 1234. Can I get a refund for my last charge?` You should see live steps and a refund proposal.
- **Show traces** shows the spans with timings and tokens.
- Click 📞 **Call**, allow the mic, and ask a question out loud.

### Gotchas

- **Cold start:** free Render services sleep after 15 minutes without traffic and take about a minute to wake. The UI shows "server waking up…". Open the app a minute before a demo.
- **The mic needs HTTPS.** Browsers only allow microphone access on HTTPS or localhost. Vercel is HTTPS, so test voice there, not on a LAN IP.
- **CORS errors in the browser console** almost always mean `CORS_ORIGINS` doesn't exactly match the page's origin. Vercel preview URLs are different origins too.
- **`NEXT_PUBLIC_API_URL` is baked in at build time.** After changing it, redeploy on Vercel.
- **Mixed content:** the API URL must be `https://`, or the browser blocks it.
- **Model ids change.** If the health check is fine but chats fail with a 404 from Groq, set `GROQ_MODEL` / `GROQ_FAST_MODEL` to current ids.

### Before you submit

- [ ] `pytest` passes, and the eval table is pasted above
- [ ] `RETRIEVAL_MIN_SIMILARITY` is set between the eval's "unanswerable max" and "answerable min"
- [ ] The live URL works end to end, including a voice call
- [ ] The demo and Loom links at the top are filled in
- [ ] No `.env` file is committed (`git ls-files | grep -E '\.env$|\.env\.local$'` prints nothing)

---

## Project layout

```
backend/app/
  main.py            API: SSE chat, speech-to-text, sessions, traces
  agent/loop.py      the state machine
  agent/tools.py     tools and business rules
  agent/guardrails.py  scope check, citation check, grounding judge
  llm/client.py      retries, failover, circuit breaker, Whisper
  rag/               chunker, ingest, hybrid retriever
backend/data/        policy docs, demo customers, sample tickets
backend/evals/       retrieval eval
backend/tests/       tests (no keys needed)
frontend/components/ chat, call bar, traces drawer
frontend/lib/        SSE client, voice pipeline
docs/LOOM_SCRIPT.md  walkthrough script
```
