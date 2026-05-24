# AI Research Agent

Portfolio project #7 — the first project where Claude *chooses* which tools to call and when to stop, rather than being forced into a single structured response.

## Features

- Enter any research topic and watch the agent work in real time
- **4 research tools** Claude picks from freely:
  - Wikipedia Search (OpenSearch API — fast title + snippet lookup)
  - Wikipedia Article (TextExtracts API — full plain text, 8 000-char cap)
  - DuckDuckGo Web Search (for current events and topics Wikipedia covers poorly)
  - URL Fetch (httpx + BeautifulSoup — reads the full text of a specific page)
- **Color-coded step stream** — blue for Wikipedia, orange for DuckDuckGo, gray for URL fetches
- **Markdown summary** rendered with marked.js when the agent is done
- **Research library sidebar** — all past sessions stored in SQLite, click any to reload
- **Duplicate detection** — if the same topic was researched in the past 7 days, a banner offers "Load saved" vs "Research again"
- **8-call safety cap** — after 8 tool calls the agent is forced to synthesize without more fetches

## Stack

| Layer     | Technology |
|-----------|------------|
| Backend   | Python · FastAPI · Anthropic SDK |
| Tools     | `httpx` · `beautifulsoup4` · `duckduckgo-search` |
| Memory    | SQLite (`sqlite3` stdlib — no server needed) |
| Streaming | SSE (Server-Sent Events) — same push pattern as #1 and #2 |
| Frontend  | Vanilla JS · `marked.js` (CDN) |
| AI        | `claude-haiku-4-5-20251001` — agent loop, no forced tool_choice |

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env         # add your ANTHROPIC_API_KEY
uvicorn backend.main:app --port 8005
```

Open http://localhost:8005

---

## The Core New Concept: Agent Loops

Projects #4, #5, and #6 used **forced single-turn tool use** — Claude was required to call exactly one specific tool and return a validated JSON object. The call pattern looked like:

```python
response = client.messages.create(
    tools=[INSIGHTS_TOOL],
    tool_choice={"type": "tool", "name": "submit_insights"},   # ← forced
    messages=[{"role": "user", "content": data}],
)
# Claude always returned exactly one tool_use block. Done.
```

This is great for structured extraction, but Claude has no agency — it can't decide what to research or when it has enough information.

### What changes in an agent loop

An agent loop removes `tool_choice` and passes the full tool list. Claude decides:
- **Which tool** to call (Wikipedia? DuckDuckGo? Fetch a specific URL?)
- **How many times** to call tools
- **When to stop** — when `stop_reason == "end_turn"`, Claude has decided it knows enough

```python
# Agent loop (simplified)
messages = [{"role": "user", "content": topic}]

while True:
    response = client.messages.create(
        tools=TOOLS,         # all 4 tools available — no tool_choice constraint
        messages=messages,
    )

    if response.stop_reason == "end_turn":
        summary = extract_text(response)
        break                # Claude decided it's done

    # Execute every tool Claude requested
    tool_results = []
    for block in response.content:
        if block.type == "tool_use":
            result = await TOOL_DISPATCH[block.name](**block.input)
            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     json.dumps(result),
            })

    # Append Claude's response + tool results to messages and loop
    messages.append({"role": "assistant", "content": response.content})
    messages.append({"role": "user",      "content": tool_results})
```

The key insight: **the messages list grows with every iteration**. Claude reads its own previous tool calls and results on each turn, building up a research context across multiple API calls. It behaves like a person taking notes before writing a summary.

### Why DuckDuckGo failures are a feature, not a bug

The system prompt tells Claude explicitly: *"DuckDuckGo can be flaky — if it fails, try a rephrased query or fall back to Wikipedia."*

When DDG fails, `web_search()` returns `[{"error": "DuckDuckGo search failed: ..."}]` rather than raising an exception. This error string goes back to Claude as a `tool_result`. Claude reads it and adapts — it might rephrase the query, try a different tool, or decide it already has enough from Wikipedia.

This is **realistic agent behavior**: the agent doesn't crash on tool failures, it incorporates failure signals into its reasoning.

### The 8-call safety cap

Without a cap, a curious agent could loop indefinitely. When `tool_call_count >= 8`, the loop calls Claude one final time with `tools=[]` — no tools available. Claude has no choice but to write a prose summary using what it already gathered. This pattern (force synthesis by removing tools) is the standard way to guarantee an agent loop terminates.

### SSE streaming (same pattern as #1 and #2)

Because the agent loop takes multiple seconds (several API calls + tool executions), we stream progress to the browser with **SSE (Server-Sent Events — a protocol where the server pushes updates over a single long-lived HTTP connection)**. Each event is a JSON line the browser receives incrementally:

```
data: {"type": "start", "topic": "Black holes"}
data: {"type": "tool_call", "tool": "search_wikipedia", "input": {"query": "Black holes"}, "count": 1, "cap": 8}
data: {"type": "tool_result", "tool": "search_wikipedia", "preview": "[{\"title\": \"Black hole\"..."}
data: {"type": "done", "text": "# Black Holes\n\nA black hole is...", "session_id": 3}
```

The browser uses a `ReadableStream` decoder (not `EventSource`) because the request is a POST — `EventSource` only supports GET. The reading logic is identical to the SSE pattern from projects #1 and #2.

### SQLite persistence

Every completed session is saved to `sessions.db` using Python's built-in `sqlite3` — no external database server needed. The schema is minimal:

```sql
CREATE TABLE sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    topic           TEXT    NOT NULL,
    summary         TEXT    NOT NULL,
    sources         TEXT    NOT NULL,    -- JSON array of URLs
    tool_call_count INTEGER NOT NULL,
    created_at      TEXT    NOT NULL     -- ISO-8601 UTC
);
```

The sidebar queries `GET /api/sessions` on load and after each completed research. Duplicate detection runs client-side by comparing the normalized topic string against the in-memory session list.

## How it works (step by step)

1. User submits a topic → POST `/api/research` returns a streaming SSE response
2. `run_agent()` is an async generator — each `yield` pushes one SSE frame to the browser
3. Claude starts with `search_wikipedia` (the system prompt prefers it as most reliable)
4. Each tool call: Claude emits a `tool_use` block → we execute it → stream result → append to messages
5. After each round, the full conversation (including tool results) is passed back to Claude
6. When Claude is satisfied, it returns `stop_reason == "end_turn"` with a prose summary
7. The summary is saved to SQLite, rendered as Markdown, and the sidebar refreshes

## Project structure

```
research-agent/
├── backend/
│   ├── __init__.py
│   ├── tools.py       # 4 tool implementations + TOOLS schema + TOOL_DISPATCH
│   └── main.py        # agent loop, SSE streaming, SQLite sessions, FastAPI routes
├── frontend/
│   └── index.html     # step stream, summary panel, research library sidebar
├── requirements.txt
└── .env.example
```
