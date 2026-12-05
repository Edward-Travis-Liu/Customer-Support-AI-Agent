"""HTTP API. Chat runs stream over Server-Sent Events: one POST per turn, the response body is the event
stream (run, step, trace, answer, done, error). Voice uses the same endpoint with mode=voice after
speech-to-text, so both modes share one agent and one session memory."""
from __future__ import annotations

import asyncio
import json
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import chaos, memory
from app.agent import crm
from app.agent.loop import AgentRun
from app.config import get_settings
from app.db import close_pool, connection, fetch, init_pool
from app.llm.client import LLMUnavailable, ProviderError, get_llm
from app.rag.embed import warmup

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
log = logging.getLogger("support_agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_pool()
    await memory.seed_tickets()               # example tickets for testers (idempotent)
    await asyncio.to_thread(warmup)          # load the embedding model before the first request
    yield
    await close_pool()


app = FastAPI(title="Customer Support Agent", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in get_settings().cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])

_active_runs: dict[str, asyncio.Task] = {}


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="chat", pattern="^(chat|voice)$")
    chaos: list[str] = []


class InterruptRequest(BaseModel):
    run_id: str
    spoken_text: str = ""


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/api/health")
async def health():
    n = (await fetch("SELECT count(*) AS n FROM chunks WHERE strategy = %s",
                     (get_settings().chunk_strategy,), one=True))["n"]
    llm = get_llm()
    return {"ok": True, "chunks": n, "providers": [
        {"name": p.name, "configured": p.configured, "models": p.models,
         "circuit_open": {m: llm.is_open(p, m) for m in set(p.models.values())}}
        for p in llm.providers]}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: str, data: dict):
        await queue.put((event, data))

    async def worker():
        chaos.activate(req.chaos)            # ContextVar: scoped to this task only
        try:
            await AgentRun(req.session_id, req.message, req.mode, get_llm(), emit).run()
        except asyncio.CancelledError:
            raise
        except Exception as e:                # last-resort safety net: never leave the UI hanging
            log.exception("agent run failed")
            await emit("error", {"message": "Something went wrong on our side. Please try again.",
                                 "detail": f"{type(e).__name__}: {e}"[:300]})
        finally:
            await queue.put(None)

    # A new message supersedes an in-flight run for the same session (e.g. voice barge-in).
    previous = _active_runs.get(req.session_id)
    if previous and not previous.done():
        previous.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(previous), timeout=2)
        except BaseException:
            pass
    task = asyncio.create_task(worker())
    _active_runs[req.session_id] = task

    async def stream():
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield _sse(*item)
        finally:
            if not task.done():           # client disconnected mid-run
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    data = await audio.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "audio too large")
    try:
        text = await get_llm().transcribe(data, audio.filename or "speech.wav", audio.content_type or "audio/wav")
    except (LLMUnavailable, ProviderError) as e:
        raise HTTPException(503, f"speech-to-text unavailable: {e}")
    return {"text": text}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    state = await memory.load_session(session_id)
    msgs = await memory.history(session_id, limit=200)
    return {"state": state.public_json(), "messages": msgs}


@app.post("/api/sessions/{session_id}/interrupt")
async def interrupt(session_id: str, req: InterruptRequest):
    return {"updated": await memory.mark_interrupted(session_id, req.run_id, req.spoken_text)}


@app.get("/api/sessions/{session_id}/runs")
async def get_runs(session_id: str):
    return {"runs": await memory.runs(session_id)}


@app.delete("/api/sessions/{session_id}")
async def reset_session(session_id: str):
    async with connection() as conn:
        await conn.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
    crm.reset(session_id)
    return {"deleted": True}


@app.get("/api/meta")
async def meta():
    """Demo helpers for the UI: chaos modes and the mock customers' test credentials."""
    return {"chaos_modes": chaos.MODES,
            "demo_customers": [{"email": c["email"], "pin": c["pin"], "tier": c["tier"],
                                "billing": c["billing"], "status": c["contract_status"]} for c in crm._SEED],
            "demo_tickets": [{"id": t["id"], "email": t["email"], "status": t["status"], "summary": t["summary"],
                              "resumable": bool(t["pending_action"])} for t in memory.DEMO_TICKETS]}
