"""
MCP Agent Sidecar for EmailAssist

Registers with the Triage Assistant MCP server and serves Outlook email
tools via HTTP callback.  Reads from a local PST file and serves results
from a TF-IDF vector store.

    python mcp_agent.py                     # defaults: localhost:4002
    python mcp_agent.py --port 4003         # custom port
    python mcp_agent.py --verbose           # DEBUG logging
    MCP_SERVER_URL=http://host:8000 python mcp_agent.py

Environment variables (all optional — sensible defaults provided):
    MCP_SERVER_URL      Triage Assistant MCP server  (default: http://localhost:8000)
    MCP_AGENT_HOST      Bind address for this agent  (default: 0.0.0.0)
    MCP_AGENT_PORT      Port for the callback server (default: 4002)
    MCP_CALLBACK_URL    Publicly reachable URL the MCP server will call back on.
                        Auto-derived from host/port if unset.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import pickle
import sys
import time
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

csv.field_size_limit(10 * 1024 * 1024)  # 10 MB — email bodies can be large

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000").rstrip("/")
MCP_AGENT_HOST = os.getenv("MCP_AGENT_HOST", "0.0.0.0")
MCP_AGENT_PORT = int(os.getenv("MCP_AGENT_PORT", "4002"))
MCP_CALLBACK_URL = os.getenv(
    "MCP_CALLBACK_URL",
    f"http://localhost:{MCP_AGENT_PORT}/mcp/v1/tools/call",
)
AGENT_NAME = "outlook-agent"
HEARTBEAT_INTERVAL = 45  # seconds (server timeout is 120s)

OUTPUT_DIR = os.path.join(SCRIPT_DIR, os.getenv("OUTPUT_DIR", "output"))
VECTOR_STORE_DIR = os.path.join(SCRIPT_DIR, os.getenv("VECTOR_STORE_DIR", "vector_store"))

LOG_DIR = os.path.join(SCRIPT_DIR, "logs")


def configure_logging(verbose: bool = False) -> None:
    """Set up logging to stderr + rotating file."""
    os.makedirs(LOG_DIR, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    # Root logger — console (stderr) + file
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(console)

    log_file = os.path.join(LOG_DIR, f"mcp_agent_{datetime.now().strftime('%Y%m%d')}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # always DEBUG to file
    file_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(file_handler)

    # Quiet noisy libraries unless verbose
    for lib in ("urllib3", "httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(lib).setLevel(logging.DEBUG if verbose else logging.WARNING)

    logging.getLogger("uvicorn.error").setLevel(level)


logger = logging.getLogger("email_mcp_agent")

# ---------------------------------------------------------------------------
# Error tracking — accumulates errors for the /errors endpoint
# ---------------------------------------------------------------------------

_recent_errors: list[dict] = []
MAX_ERROR_HISTORY = 100


def _record_error(context: str, error: Exception, tool_name: str = None,
                  arguments: dict = None) -> dict:
    """Record a structured error for both logging and API response."""
    tb = traceback.format_exc()
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent": AGENT_NAME,
        "context": context,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": tb if tb.strip() != "NoneType: None" else None,
    }
    if tool_name:
        entry["tool_name"] = tool_name
    if arguments:
        entry["arguments"] = {k: str(v)[:200] for k, v in arguments.items()}

    # Log the full detail
    logger.error("ERROR in %s: %s: %s", context, type(error).__name__, error)
    if entry["traceback"]:
        logger.error("Traceback:\n%s", entry["traceback"])

    # Keep recent history
    _recent_errors.append(entry)
    if len(_recent_errors) > MAX_ERROR_HISTORY:
        _recent_errors.pop(0)

    return entry


# ---------------------------------------------------------------------------
# Tool definitions — matches the Triage Assistant outlook_agent expectations
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_emails",
        "description": "Search emails from the local Outlook PST extract. "
                       "Supports semantic search via query text, or filter by "
                       "folder, sender, read status, or date range.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query text (semantic search) or "
                                   "filter expression like 'isRead eq false'",
                },
                "maxResults": {
                    "type": "integer",
                    "description": "Max results to return",
                    "default": 30,
                },
                "folder": {
                    "type": "string",
                    "description": "Filter by folder name (e.g. 'Inbox', 'Projects')",
                },
                "sender": {
                    "type": "string",
                    "description": "Filter by sender name or email (partial match)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_email",
        "description": "Get a single email by its message ID",
        "inputSchema": {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "The email message ID",
                },
            },
            "required": ["message_id"],
        },
    },
    {
        "name": "list_folders",
        "description": "List all email folders and their item counts",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_calendar_events",
        "description": "Get calendar events from Outlook. "
                       "Currently unavailable — PST-only mode does not include calendar data.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeframe": {
                    "type": "string",
                    "description": "Time range (e.g. 'next_7_days', 'today')",
                    "default": "next_7_days",
                },
            },
        },
    },
    {
        "name": "get_tasks",
        "description": "Get Outlook tasks. "
                       "Currently unavailable — PST-only mode does not include task data.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Filter by status (e.g. 'notCompleted', 'all')",
                    "default": "notCompleted",
                },
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Email data store — loaded from CSV + vector store on startup
# ---------------------------------------------------------------------------

_emails: list[dict] = []
_vectorizer = None
_tfidf_matrix = None
_vector_index: list[dict] = []
_data_load_errors: list[str] = []


def _load_email_data():
    """Load emails from CSV and vector store artifacts."""
    global _emails, _vectorizer, _tfidf_matrix, _vector_index

    # Load CSV
    csv_path = os.path.join(OUTPUT_DIR, "emails_output.csv")
    logger.info("Loading email CSV from: %s", csv_path)

    if not os.path.exists(csv_path):
        msg = f"Email CSV not found at {csv_path} — run email_extractor.py first"
        logger.error(msg)
        _data_load_errors.append(msg)
        return

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            _emails = list(reader)
        logger.info("Loaded %d emails from CSV (columns: %s)",
                     len(_emails),
                     list(_emails[0].keys()) if _emails else "none")
    except Exception as e:
        msg = f"Failed to read CSV {csv_path}: {type(e).__name__}: {e}"
        logger.error(msg)
        logger.error("Traceback:\n%s", traceback.format_exc())
        _data_load_errors.append(msg)
        return

    # Load vector store
    vec_path = os.path.join(VECTOR_STORE_DIR, "vectorizer.pkl")
    emb_path = os.path.join(VECTOR_STORE_DIR, "embeddings.pkl")
    idx_path = os.path.join(VECTOR_STORE_DIR, "index.json")

    missing = [p for p in [vec_path, emb_path, idx_path] if not os.path.exists(p)]
    if missing:
        msg = f"Vector store incomplete — missing: {[os.path.basename(p) for p in missing]}"
        logger.warning(msg)
        _data_load_errors.append(msg)
        return

    try:
        with open(vec_path, "rb") as f:
            _vectorizer = pickle.load(f)
        logger.debug("Loaded vectorizer from %s", vec_path)

        with open(emb_path, "rb") as f:
            _tfidf_matrix = pickle.load(f)
        logger.debug("Loaded embeddings: shape=%s", _tfidf_matrix.shape)

        with open(idx_path, "r", encoding="utf-8") as f:
            _vector_index = json.load(f)
        logger.debug("Loaded vector index: %d entries", len(_vector_index))

        logger.info("Vector store loaded: %d docs, %d features",
                     _tfidf_matrix.shape[0], _tfidf_matrix.shape[1])
    except Exception as e:
        msg = f"Failed to load vector store: {type(e).__name__}: {e}"
        logger.error(msg)
        logger.error("Traceback:\n%s", traceback.format_exc())
        _data_load_errors.append(msg)


def _semantic_search(query: str, top_k: int = 30) -> list[dict]:
    """Search emails using TF-IDF cosine similarity."""
    logger.debug("Semantic search: query=%r top_k=%d", query[:100], top_k)

    if _vectorizer is None or _tfidf_matrix is None:
        logger.warning("Semantic search unavailable — vector store not loaded")
        return []

    query_vec = _vectorizer.transform([query])
    scores = cosine_similarity(query_vec, _tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0.01:
            result = _vector_index[idx].copy()
            result["relevance_score"] = round(float(scores[idx]), 4)
            # Attach body from CSV if available
            msg_id = result.get("message_id", "")
            for email in _emails:
                if email.get("message_id") == msg_id:
                    result["body_text"] = email.get("body_text", "")[:2000]
                    break
            results.append(result)

    logger.debug("Semantic search returned %d results (top score: %.4f)",
                 len(results), results[0]["relevance_score"] if results else 0)
    return results


def _filter_emails(query: str = "", max_results: int = 30,
                   folder: str = None, sender: str = None) -> list[dict]:
    """Filter emails by metadata criteria."""
    logger.debug("Filter search: query=%r folder=%r sender=%r max=%d",
                 query[:100] if query else "", folder, sender, max_results)
    results = []

    # Parse OData-style filters from Triage Assistant
    check_unread = False
    if query and "isread eq false" in query.lower():
        check_unread = True
        logger.debug("OData filter detected: isRead eq false — filtering unread only")
        query = ""  # Consumed the filter

    for email in _emails:
        if max_results and len(results) >= max_results:
            break

        if check_unread and email.get("is_read", "").lower() == "true":
            continue

        if folder and folder.lower() not in email.get("folder", "").lower():
            continue

        if sender:
            sender_match = (
                sender.lower() in email.get("sender_name", "").lower()
                or sender.lower() in email.get("sender_email", "").lower()
            )
            if not sender_match:
                continue

        # Strip body for list results (keep it concise)
        result = {k: v for k, v in email.items() if k != "body_text"}
        result["body_preview"] = (email.get("body_text", "") or "")[:300]
        results.append(result)

    logger.debug("Filter search returned %d results", len(results))
    return results


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Route an MCP tool call to the appropriate handler.

    Returns a dict with either:
      {"content": [...]}  on success
      {"error": "...", "error_type": "...", "agent": "...", ...}  on failure
    This matches the Triage Assistant's expected error format.
    """
    logger.info("  dispatch: tool=%s args=%s", name,
                json.dumps(arguments, default=str)[:300])

    if name == "search_emails":
        query = arguments.get("query", "")
        max_results = arguments.get("maxResults", 30)
        folder = arguments.get("folder")
        sender = arguments.get("sender")

        if not _emails:
            return _tool_error(name, arguments,
                               "No email data loaded — run email_extractor.py first",
                               "DataNotLoaded")

        # If query looks like a filter expression, use metadata filtering
        is_filter = any(kw in query.lower() for kw in [
            "isread eq", "isread ne", "eq false", "eq true",
        ]) if query else True

        if not query or is_filter:
            results = _filter_emails(query, max_results, folder, sender)
            logger.info("  search_emails: filter returned %d results "
                        "(query=%r, folder=%r, sender=%r)",
                        len(results), query[:50] if query else "", folder, sender)
        else:
            if _vectorizer is None:
                return _tool_error(name, arguments,
                                   "Vector store not loaded — semantic search unavailable. "
                                   "Run email_extractor.py to build the vector store.",
                                   "VectorStoreNotLoaded")
            results = _semantic_search(query, max_results)
            # Apply post-filters
            if folder:
                results = [r for r in results if folder.lower() in r.get("folder", "").lower()]
            if sender:
                results = [r for r in results
                           if sender.lower() in r.get("sender_name", "").lower()
                           or sender.lower() in r.get("sender_email", "").lower()]
            logger.info("  search_emails: semantic returned %d results (query=%r)",
                        len(results), query[:50])

        return {"content": results}

    if name == "get_email":
        msg_id = arguments.get("message_id")
        if not msg_id:
            return _tool_error(name, arguments,
                               "Missing required parameter: message_id",
                               "ValidationError")
        for email in _emails:
            if email.get("message_id") == msg_id:
                logger.info("  get_email: found message_id=%s subject=%r",
                            msg_id[:30], email.get("subject", "")[:60])
                return {"content": [email]}

        logger.warning("  get_email: message_id=%s not found in %d emails",
                       msg_id[:50], len(_emails))
        return _tool_error(name, arguments,
                           f"Email not found: {msg_id}. "
                           f"There are {len(_emails)} emails loaded. "
                           f"Use search_emails to find valid message IDs.",
                           "NotFound")

    if name == "list_folders":
        folder_counts: dict[str, int] = {}
        for email in _emails:
            f = email.get("folder", "Unknown")
            folder_counts[f] = folder_counts.get(f, 0) + 1
        folders = [{"name": k, "count": v} for k, v in sorted(folder_counts.items())]
        logger.info("  list_folders: %d folders, %d total emails",
                    len(folders), sum(f["count"] for f in folders))
        return {"content": folders}

    if name == "get_calendar_events":
        logger.info("  get_calendar_events: stub — PST mode, no calendar data")
        return {
            "content": [],
            "message": "Calendar events not available in PST-only mode. "
                       "Connect via Microsoft Graph API for calendar access.",
        }

    if name == "get_tasks":
        logger.info("  get_tasks: stub — PST mode, no task data")
        return {
            "content": [],
            "message": "Tasks not available in PST-only mode. "
                       "Connect via Microsoft Graph API for task access.",
        }

    return _tool_error(name, arguments,
                       f"Unknown tool: {name}. Available tools: "
                       f"{[t['name'] for t in TOOL_DEFINITIONS]}",
                       "UnknownTool")


def _tool_error(tool_name: str, arguments: dict, message: str,
                error_type: str = "ToolError") -> dict:
    """Build a structured error response matching the Triage Assistant format."""
    entry = {
        "error": message,
        "error_type": error_type,
        "agent": AGENT_NAME,
        "tool_name": tool_name,
        "arguments": {k: str(v)[:200] for k, v in (arguments or {}).items()},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    logger.error("Tool error [%s] %s: %s (args: %s)",
                 error_type, tool_name, message,
                 json.dumps(entry["arguments"], default=str)[:300])
    _recent_errors.append(entry)
    if len(_recent_errors) > MAX_ERROR_HISTORY:
        _recent_errors.pop(0)
    return entry


# ---------------------------------------------------------------------------
# MCP server registration helpers
# ---------------------------------------------------------------------------

async def register_with_server(http: httpx.AsyncClient) -> bool:
    """Register this agent and its tools with the MCP server."""
    url = f"{MCP_SERVER_URL}/mcp/v1/agents/register"
    payload = {
        "agent_name": AGENT_NAME,
        "callback_url": MCP_CALLBACK_URL,
        "tools": TOOL_DEFINITIONS,
        "metadata": {
            "version": "1.0.0",
            "description": "Outlook email integration via local PST extract",
            "emails_loaded": len(_emails),
            "vector_store_ready": _vectorizer is not None,
            "data_errors": _data_load_errors if _data_load_errors else None,
        },
    }
    logger.info(">>> REGISTER  POST %s", url)
    logger.info("    agent=%s  callback=%s  tools=%s  emails=%d  vector_store=%s",
                AGENT_NAME, MCP_CALLBACK_URL,
                [t["name"] for t in TOOL_DEFINITIONS],
                len(_emails), _vectorizer is not None)
    try:
        resp = await http.post(url, json=payload)
        logger.info("<<< REGISTER  status=%s  body=%s", resp.status_code, resp.text[:500])
        resp.raise_for_status()
        data = resp.json()
        logger.info("Registered with MCP server — tools: %s", data.get("tool_names", []))
        return True
    except httpx.HTTPStatusError as e:
        err = _record_error("registration", e)
        logger.error("Registration HTTP %s — response body: %s",
                     e.response.status_code, e.response.text[:1000])
        return False
    except httpx.ConnectError as e:
        logger.error("Registration CONNECT FAILED: %s (MCP server at %s unreachable)",
                     e, MCP_SERVER_URL)
        return False
    except Exception as e:
        _record_error("registration", e)
        return False


async def unregister_from_server(http: httpx.AsyncClient) -> None:
    """Cleanly unregister on shutdown."""
    url = f"{MCP_SERVER_URL}/mcp/v1/agents/unregister"
    logger.info(">>> UNREGISTER  POST %s", url)
    try:
        resp = await http.post(url, json={"agent_name": AGENT_NAME})
        logger.info("<<< UNREGISTER  status=%s  body=%s",
                     resp.status_code, resp.text[:300])
    except Exception as e:
        logger.warning("Failed to unregister (server may be down): %s: %s",
                       type(e).__name__, e)


_registered = False


async def heartbeat_loop(http: httpx.AsyncClient) -> None:
    """Send periodic heartbeats.  If not yet registered, retry registration."""
    global _registered
    while True:
        await asyncio.sleep(HEARTBEAT_INTERVAL)
        if not _registered:
            logger.info("Not registered yet — attempting registration...")
            _registered = await register_with_server(http)
            continue
        try:
            url = f"{MCP_SERVER_URL}/mcp/v1/agents/heartbeat"
            resp = await http.post(url, json={"agent_name": AGENT_NAME})
            resp.raise_for_status()
            logger.debug("Heartbeat OK (status=%s)", resp.status_code)
        except httpx.HTTPStatusError as e:
            logger.warning("Heartbeat HTTP error: %s — body: %s",
                           e.response.status_code, e.response.text[:300])
            if e.response.status_code == 404:
                logger.info("Server doesn't know us — will re-register next cycle")
            _registered = False
        except Exception as e:
            logger.warning("Heartbeat failed: %s: %s — will retry next cycle",
                           type(e).__name__, e)
            _registered = False


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

class ToolCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load data, register + start heartbeat.  Shutdown: unregister."""
    logger.info("=" * 60)
    logger.info("EmailAssist MCP Agent starting up")
    logger.info("  agent_name:   %s", AGENT_NAME)
    logger.info("  callback_url: %s", MCP_CALLBACK_URL)
    logger.info("  mcp_server:   %s", MCP_SERVER_URL)
    logger.info("  output_dir:   %s", OUTPUT_DIR)
    logger.info("  vector_store: %s", VECTOR_STORE_DIR)
    logger.info("  log_dir:      %s", LOG_DIR)
    logger.info("=" * 60)

    # Load email data and vector store
    _load_email_data()

    if _data_load_errors:
        logger.warning("Data load completed with %d error(s):", len(_data_load_errors))
        for err in _data_load_errors:
            logger.warning("  - %s", err)

    http = httpx.AsyncClient(timeout=30.0)
    app.state.http = http

    global _registered
    _registered = await register_with_server(http)
    if not _registered:
        logger.warning(
            "Could not register with MCP server at %s — "
            "will retry every %ds on heartbeat cycle.",
            MCP_SERVER_URL, HEARTBEAT_INTERVAL,
        )

    heartbeat_task = asyncio.create_task(heartbeat_loop(http))
    app.state.heartbeat_task = heartbeat_task

    logger.info("Startup complete. Serving %d emails, vector_store=%s",
                len(_emails), _vectorizer is not None)

    yield

    logger.info("Shutting down...")
    heartbeat_task.cancel()
    await unregister_from_server(http)
    await http.aclose()
    logger.info("Shutdown complete.")


app = FastAPI(title="EmailAssist MCP Agent", lifespan=lifespan)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all: return structured JSON errors instead of HTML 500s."""
    entry = _record_error(f"unhandled {request.method} {request.url.path}", exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": str(exc),
            "error_type": type(exc).__name__,
            "agent": AGENT_NAME,
            "path": str(request.url.path),
            "traceback": entry.get("traceback"),
        },
    )


@app.post("/mcp/v1/tools/call")
async def tool_call(req: ToolCallRequest):
    """Callback endpoint — the MCP server routes tool invocations here."""
    logger.info("=" * 40)
    logger.info("INBOUND TOOL CALL: %s", req.name)
    logger.info("  args: %s", json.dumps(req.arguments, default=str)[:500])
    start = time.time()

    try:
        result = dispatch_tool(req.name, req.arguments)
        elapsed = time.time() - start

        if "error" in result:
            # Structured error — return 200 with error payload
            # (matches MCP server.py expectation: it checks for "error" key)
            logger.warning("  TOOL CALL FAILED: %s — %s (%.2fs)",
                           req.name, result["error"][:200], elapsed)
            return result

        content = result.get("content", [])
        count = len(content) if isinstance(content, list) else 1
        logger.info("  TOOL CALL OK: %s — %d items in %.2fs", req.name, count, elapsed)
        return result

    except Exception as e:
        elapsed = time.time() - start
        entry = _record_error(f"tool_call:{req.name}", e,
                              tool_name=req.name, arguments=req.arguments)
        logger.error("  TOOL CALL EXCEPTION: %s — %s: %s (%.2fs)",
                     req.name, type(e).__name__, e, elapsed)

        # Return structured error as JSON body (not HTTP 500)
        # so the MCP server can read the error detail
        return {
            "error": f"{type(e).__name__}: {e}",
            "error_type": type(e).__name__,
            "agent": AGENT_NAME,
            "tool_name": req.name,
            "arguments": {k: str(v)[:200] for k, v in req.arguments.items()},
            "traceback": entry.get("traceback"),
            "elapsed_seconds": round(elapsed, 3),
        }


@app.get("/health")
async def health():
    """Quick health check — used by MCP server and monitoring."""
    return {
        "agent": AGENT_NAME,
        "status": "running",
        "registered": _registered,
        "emails_loaded": len(_emails),
        "vector_store": _vectorizer is not None,
        "tools": [t["name"] for t in TOOL_DEFINITIONS],
        "mcp_server": MCP_SERVER_URL,
        "callback_url": MCP_CALLBACK_URL,
        "data_errors": _data_load_errors if _data_load_errors else None,
        "recent_error_count": len(_recent_errors),
    }


@app.get("/status")
async def status():
    """Deep status check — verifies the MCP server sees us."""
    checks = {
        "agent": AGENT_NAME,
        "registered_locally": _registered,
        "emails_loaded": len(_emails),
        "vector_store_ready": _vectorizer is not None,
        "data_load_errors": _data_load_errors if _data_load_errors else None,
        "recent_errors": len(_recent_errors),
    }

    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            resp = await http.get(f"{MCP_SERVER_URL}/health")
            resp.raise_for_status()
            server_health = resp.json()
            checks["mcp_server_reachable"] = True
            checks["mcp_server_agents"] = server_health.get("agents_connected", "?")
            checks["mcp_server_health"] = server_health

            resp2 = await http.get(f"{MCP_SERVER_URL}/mcp/v1/agents/{AGENT_NAME}")
            if resp2.status_code == 200:
                agent_info = resp2.json()
                checks["server_sees_us"] = True
                checks["server_agent_info"] = agent_info
            else:
                checks["server_sees_us"] = False
                checks["server_agent_lookup"] = {
                    "status": resp2.status_code,
                    "body": resp2.text[:300],
                }
    except Exception as e:
        checks["mcp_server_reachable"] = False
        checks["mcp_server_error"] = f"{type(e).__name__}: {e}"

    return checks


@app.get("/errors")
async def errors(limit: int = 20):
    """Return recent errors for diagnostics."""
    return {
        "agent": AGENT_NAME,
        "total_errors": len(_recent_errors),
        "data_load_errors": _data_load_errors,
        "recent_errors": _recent_errors[-limit:],
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EmailAssist MCP Agent")
    parser.add_argument("--host", default=MCP_AGENT_HOST, help="Bind address")
    parser.add_argument("--port", type=int, default=MCP_AGENT_PORT, help="Port")
    parser.add_argument("--verbose", action="store_true", help="DEBUG logging")
    args = parser.parse_args()

    configure_logging(verbose=args.verbose)

    logger.info("Starting EmailAssist MCP Agent on %s:%s", args.host, args.port)

    uvicorn.run(
        "mcp_agent:app",
        host=args.host,
        port=args.port,
        log_level="debug" if args.verbose else "info",
    )


if __name__ == "__main__":
    main()
