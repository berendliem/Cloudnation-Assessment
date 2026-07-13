"""Local web layer for the RAG demo: FastAPI serving static/index.html + an SSE chat endpoint.

GET  /            -> static/index.html
GET  /api/roles   -> list of RBAC_MAP role names, for the role <select>
POST /api/ask     -> text/event-stream: meta -> token* -> done (or error)

`ask_events` is a plain (non-async) generator: Starlette runs sync iterators for
StreamingResponse in a threadpool, so it reuses all the existing blocking
retrieve.py/cache.py/crag_graph.py code unchanged — no async bridging needed.

Single-user local demo assumption: one threadpool worker per in-flight request,
no request queueing/concurrency limits. See ARCHITECTURE.md.
"""

import asyncio
import datetime
import json
import logging
import time
from contextlib import asynccontextmanager

logger = logging.getLogger("rag.app")

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

import cache
import config
import crag_graph
import retrieve

STATIC_DIR = config.REPO_ROOT / "static"
CITATION_RE = crag_graph.CITATION_RE  # single source of truth lives in crag_graph.py


def _warmup() -> None:
    """Load dense/sparse/reranker ONNX models and open Qdrant/Redis connections once at
    startup instead of on the first UI query (~15-20s cold, invisible to the first real user)."""
    role = next(iter(config.RBAC_MAP))
    embedding = retrieve.embed_query("warmup")
    retrieve.hybrid_search("warmup", role)
    cache.lookup("warmup", role, embedding)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(_warmup)
    yield


app = FastAPI(lifespan=lifespan)


class AskRequest(BaseModel):
    query: str
    role: str
    lang: str = "nl"
    as_of: str | None = None


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _extract_citations(answer: str) -> list:
    seen, citations = set(), []
    for match in CITATION_RE.findall(answer):
        if match not in seen:
            seen.add(match)
            citations.append(match)
    return citations


def ask_events(query: str, role: str, lang: str = "nl", as_of: str = None):
    """Plain generator (not async def) — see module docstring."""
    start = time.perf_counter()
    try:
        embedding = retrieve.embed_query(query)
        cached_answer, cosine_score = cache.lookup(query, role, embedding, lang, as_of)

        if cached_answer is not None:
            yield _sse(
                "meta",
                {
                    "cache_hit": True,
                    "cosine": cosine_score,
                    "grade": None,
                    "rewrite_count": 0,
                    "chunks": [],
                    "stage_latencies": {},
                },
            )
            yield _sse("token", {"delta": cached_answer})
            total_ms = (time.perf_counter() - start) * 1000
            yield _sse(
                "done",
                {
                    "answer": cached_answer,
                    "citations": _extract_citations(cached_answer),
                    "total_ms": total_ms,
                    "ttft_ms": total_ms,
                    "cache_hit": True,
                },
            )
            return

        control = crag_graph.run_control_loop(query, role, lang, as_of)
        state = control["state"]
        yield _sse(
            "meta",
            {
                "cache_hit": False,
                "cosine": cosine_score,
                "grade": state.get("relevance"),
                "rewrite_count": state.get("rewrite_count", 0),
                "chunks": state.get("retrieved", []),
                "stage_latencies": state.get("stage_ms", {}),
            },
        )

        if control["decision"] == "fallback":
            # not cached — matches existing demo behavior (crag_graph.fallback_node)
            yield _sse("token", {"delta": config.FALLBACK_MESSAGE})
            total_ms = (time.perf_counter() - start) * 1000
            yield _sse(
                "done",
                {
                    "answer": config.FALLBACK_MESSAGE,
                    "citations": [],
                    "total_ms": total_ms,
                    "ttft_ms": total_ms,
                    "cache_hit": False,
                },
            )
            return

        client = crag_graph.get_anthropic_client()
        answer_parts = []
        ttft_ms = None
        with client.messages.stream(**crag_graph.generate_kwargs(state)) as stream:
            for text in stream.text_stream:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - start) * 1000
                answer_parts.append(text)
                yield _sse("token", {"delta": text})

        answer = "".join(answer_parts)
        unverified_citations = crag_graph.verify_citations(answer, state.get("retrieved", []))
        if not unverified_citations:
            # A possibly-hallucinated answer must never be served from cache for 24h —
            # only cache answers whose citations are fully grounded in retrieved chunks.
            cache.store(query, role, answer, embedding, lang, as_of)
        total_ms = (time.perf_counter() - start) * 1000
        yield _sse(
            "done",
            {
                "answer": answer,
                "citations": _extract_citations(answer),
                "unverified_citations": unverified_citations,
                "total_ms": total_ms,
                "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                "cache_hit": False,
            },
        )
    except Exception:
        # Log details server-side; send the client a generic message so upstream
        # exception text (SDK request/response bodies, internal paths) never leaks.
        logger.exception("ask_events failed for role=%s", role)
        yield _sse("error", {"message": "Er ging iets mis bij het beantwoorden. Probeer het opnieuw."})


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/roles")
def roles():
    return list(config.RBAC_MAP)


@app.post("/api/ask")
def ask(request: AskRequest):
    if request.role not in config.RBAC_MAP:
        return JSONResponse(status_code=400, content={"error": f"Unknown role '{request.role}'"})
    if request.lang not in ("nl", "en"):
        return JSONResponse(status_code=400, content={"error": f"Unknown lang '{request.lang}'"})
    if request.as_of is not None:
        try:
            datetime.date.fromisoformat(request.as_of)
        except ValueError:
            return JSONResponse(status_code=400, content={"error": f"Invalid as_of date '{request.as_of}', expected YYYY-MM-DD"})
    return StreamingResponse(
        ask_events(request.query, request.role, request.lang, request.as_of), media_type="text/event-stream"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
