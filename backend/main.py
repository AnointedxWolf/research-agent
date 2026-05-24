"""
AI Research Agent — FastAPI backend

Key concepts introduced in this project (portfolio #7):

  Agent loop
    Unlike projects #4–6 where Claude made one structured tool call per request,
    here Claude drives multiple tool calls in a while-loop until it decides to stop.
    Pattern:
        messages = [{"role": "user", "content": topic}]
        while True:
            response = claude.call(tools=TOOLS, messages=messages)
            if response.stop_reason == "end_turn":   # Claude is done
                break
            if tool_calls > CAP:                     # safety ceiling
                response = claude.call(tools=None, ...)  # force synthesis
                break
            execute tools → append results to messages → loop

  SSE (Server-Sent Events)
    Server pushes incremental updates to the browser over a single long-lived
    HTTP connection. Each event is a JSON line: "data: {...}\n\n"
    The browser uses EventSource to receive them without polling.

  SQLite (Structured Query Language Lite)
    A file-based relational database built into Python's standard library.
    No server process needed — the database is a single .db file.
    Used here to persist completed research sessions so the sidebar can
    show "already researched" results.
"""

import asyncio
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import truststore
truststore.inject_into_ssl()

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.tools import TOOLS, TOOL_DISPATCH

# ── Config ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not API_KEY:
    raise RuntimeError("ANTHROPIC_API_KEY is not set.")

MODEL    = "claude-haiku-4-5-20251001"
TOOL_CAP = 8   # max tool calls before forcing synthesis

client   = Anthropic(api_key=API_KEY, max_retries=3)
app      = FastAPI(title="AI Research Agent")
FRONTEND = PROJECT_ROOT / "frontend"

# ── SQLite session store ──────────────────────────────────────────────────────

DB_PATH = PROJECT_ROOT / "sessions.db"

def init_db():
    """Create the sessions table if it doesn't exist yet.

    Called once at startup. SQLite creates the .db file automatically
    if it doesn't exist — no migration scripts needed for a demo project.
    """
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            topic          TEXT    NOT NULL,
            summary        TEXT    NOT NULL,
            sources        TEXT    NOT NULL,   -- JSON array of URLs/titles
            tool_call_count INTEGER NOT NULL,
            created_at     TEXT    NOT NULL    -- ISO-8601 UTC string
        )
    """)
    con.commit()
    con.close()

init_db()


def save_session(topic: str, summary: str, sources: list, tool_call_count: int) -> int:
    """Insert a completed research session and return its new row id."""
    con = sqlite3.connect(DB_PATH)
    cur = con.execute(
        "INSERT INTO sessions (topic, summary, sources, tool_call_count, created_at) VALUES (?,?,?,?,?)",
        (topic, summary, json.dumps(sources), tool_call_count,
         datetime.now(timezone.utc).isoformat()),
    )
    con.commit()
    session_id = cur.lastrowid
    con.close()
    return session_id


def list_sessions() -> list[dict]:
    """Return all past sessions, newest first."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT id, topic, summary, sources, tool_call_count, created_at "
        "FROM sessions ORDER BY id DESC"
    ).fetchall()
    con.close()
    return [dict(r) for r in rows]


# ── SSE helper ────────────────────────────────────────────────────────────────

def sse(event_type: str, payload: dict) -> str:
    """Format one Server-Sent Events frame.

    SSE wire format (from the HTML spec):
        data: <json>\n\n

    The double newline signals end-of-event to the browser's EventSource parser.
    We embed `type` inside the JSON so the frontend can switch on it.
    """
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


# ── Agent loop ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a thorough AI research assistant. When given a topic:

1. ALWAYS start with search_wikipedia — it is the most reliable source.
2. Use get_wikipedia_article to read the full text of the most relevant result.
3. Use web_search for current events, recent statistics, or topics Wikipedia covers poorly.
   DuckDuckGo can be flaky — if it fails or returns irrelevant results, try a rephrased
   query OR fall back to Wikipedia. Never give up after one DuckDuckGo failure.
4. Use fetch_url only to read the full text of a specific promising URL from web_search.

Gather enough information to write a thorough, well-sourced summary. When you have
sufficient information, stop calling tools and write your final summary as plain prose.
Include specific facts, names, and figures from your research. Aim for 3–5 paragraphs."""


async def run_agent(topic: str):
    """Async generator that yields SSE frames as the agent loop progresses.

    This is the core of the project. Walk through it step by step:

      1. Yield a 'start' event so the browser can show a spinner.
      2. Build an initial messages list: just the user's topic.
      3. Loop: call Claude with the full tool list.
         - Claude returns a response with stop_reason == "tool_use" if it wants
           to call tools, or "end_turn" if it's done.
      4. For each tool_use block: run the tool, stream the result back to the
         browser, then append both the assistant message and the tool_result
         to messages so Claude has full context on the next turn.
      5. If tool_call_count hits TOOL_CAP, call Claude one final time with
         tools=None — this forces it to synthesize without calling more tools.
      6. Yield a 'done' event with the final summary text and saved session_id.
    """
    messages      = [{"role": "user", "content": topic}]
    tool_call_count = 0
    sources       = []

    yield sse("start", {"topic": topic})

    while True:
        # Call Claude.  asyncio.to_thread() runs the synchronous Anthropic SDK
        # call in a background thread so it doesn't block FastAPI's event loop.
        cap_reached = tool_call_count >= TOOL_CAP
        response = await asyncio.to_thread(
            lambda: client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                tools=[] if cap_reached else TOOLS,
                # When cap is reached we don't pass tool_choice — we just omit tools,
                # which signals to Claude that it should write a final answer.
                messages=messages,
            )
        )

        if cap_reached:
            yield sse("cap_reached", {"message": f"Tool call limit ({TOOL_CAP}) reached — synthesizing."})

        # Extract all text and tool_use blocks from the response
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
        text_blocks     = [b for b in response.content if b.type == "text"]

        # If there are no tool calls, Claude is done — grab the text summary.
        if not tool_use_blocks or response.stop_reason == "end_turn":
            summary = "\n\n".join(b.text for b in text_blocks if b.text).strip()
            session_id = await asyncio.to_thread(
                lambda: save_session(topic, summary, sources, tool_call_count)
            )
            yield sse("done", {"text": summary, "session_id": session_id})
            return

        # Append Claude's full response (including tool_use blocks) to messages.
        # The Anthropic API requires the assistant turn to be added before tool results.
        messages.append({"role": "assistant", "content": response.content})

        # Execute each tool Claude requested, stream the result, collect into tool_results.
        tool_results = []
        for block in tool_use_blocks:
            tool_call_count += 1
            tool_name  = block.name
            tool_input = block.input

            yield sse("tool_call", {
                "tool":  tool_name,
                "input": tool_input,
                "count": tool_call_count,
                "cap":   TOOL_CAP,
            })

            # Dispatch to the matching async function in tools.py
            func = TOOL_DISPATCH.get(tool_name)
            if func is None:
                result = {"error": f"Unknown tool: {tool_name}"}
            else:
                result = await func(**tool_input)

            # Track URLs so we can store them in the session
            if isinstance(result, dict) and "url" in result:
                sources.append(result["url"])
            elif isinstance(result, list):
                for item in result:
                    if isinstance(item, dict) and "url" in item:
                        sources.append(item["url"])

            result_str = json.dumps(result)

            yield sse("tool_result", {
                "tool":    tool_name,
                "preview": result_str[:150] + ("…" if len(result_str) > 150 else ""),
            })

            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     result_str,
            })

        # Append all tool results as a user turn so Claude sees them on the next iteration.
        messages.append({"role": "user", "content": tool_results})


# ── FastAPI endpoints ─────────────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    topic: str


@app.get("/api/sessions")
async def api_sessions():
    """Return all past research sessions for the sidebar."""
    sessions = await asyncio.to_thread(list_sessions)
    return JSONResponse(sessions)


@app.post("/api/research")
async def api_research(req: ResearchRequest):
    """Stream the agent loop as Server-Sent Events.

    The browser connects with EventSource and receives one JSON event per line
    as the agent calls tools and eventually produces a summary.

    media_type="text/event-stream" is the MIME type required by the SSE spec.
    """
    topic = req.topic.strip()
    if not topic:
        raise HTTPException(status_code=422, detail="topic is required")

    return StreamingResponse(run_agent(topic), media_type="text/event-stream")


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
