# Enterprise RAG Demo — Tax Authority

A working, end-to-end demo of an enterprise RAG architecture for a Tax
Authority: hierarchical legal-document chunking, hybrid (dense + sparse)
retrieval with cross-encoder reranking, LangGraph Corrective-RAG, a
role-scoped semantic cache, mandatory RBAC as a pre-retrieval filter, and a
CI-gated eval suite. See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the full
design rationale (cites exact config values and code).

## Quick start

```powershell
docker compose up -d                              # Qdrant + Redis (named volumes)

py -3.14 -m venv .venv                             # or: py -3.12 -m venv .venv if a wheel is missing
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:ANTHROPIC_API_KEY = "sk-ant-..."              # needed for CRAG generation/grading and eval

python ingest.py                                   # parse corpus, embed, upsert into Qdrant
python demo.py                                      # 5 scripted scenarios
python eval.py                                       # DeepEval quality gate (exits 1 if below threshold)
```

No Anthropic account? Set `$env:OPENROUTER_API_KEY = "sk-or-..."` instead —
OpenRouter's Anthropic-Messages-compatible endpoint routes to the same
Claude models, and `config.py` picks it up automatically (`ANTHROPIC_API_KEY`
wins if both are set). Override `GENERATION_MODEL`/`JUDGE_MODEL` env vars if
your OpenRouter account uses different model slugs.

Without Docker: `python ingest.py --dry-run` parses the corpus and prints
the chunk table (doc_id, artikel, lid, classification) with no external
services needed — useful for reviewing the chunker in isolation.

Without `ANTHROPIC_API_KEY`/`OPENROUTER_API_KEY`: `demo.py` still runs
scenarios 1 (ECLI ranking) and 3 (RBAC), which are retrieval-only; scenarios
2, 4 and 5 (CRAG generation) print a clear "skipped" message instead of
crashing.

## Web UI (`app.py`)

```powershell
python app.py                                      # serves on http://127.0.0.1:8000
```

A locally hosted chat UI over the same pipeline. Open `http://127.0.0.1:8000`,
pick a role (`helpdesk` / `tax_advisor` / `fiod_investigator`), and ask a
question. Each answer **streams** token-by-token over Server-Sent Events, with
a **TTFT** (time-to-first-token) badge and a collapsible **pipeline trace** per
answer: cache hit/miss + cosine score, the CRAG relevance grade, rewrite count,
per-stage latencies, and the retrieved chunks with their `classification` — so
you can watch RBAC and Corrective-RAG work rather than take them on faith. Ask
the same question twice to see the cache turn a multi-second cold answer into a
~10 ms cache hit (measured; see the "Measured on this demo" table in
[ARCHITECTURE.md](ARCHITECTURE.md) for the full cold-path breakdown vs. the
1.5s production TTFT budget).

Needs the same `ANTHROPIC_API_KEY`/`OPENROUTER_API_KEY` and running containers
as `demo.py`, and `python ingest.py` must have populated Qdrant first. It's a
single-user local demo: no login (the role dropdown is the documented trust
boundary), no chat history, no multi-turn memory — see
[ARCHITECTURE.md](ARCHITECTURE.md) for the SSE event schema and scope notes.

## Demo scenarios (`demo.py`)

1. **ECLI exact-match** — prints dense-only rank, sparse-only rank, and
   RRF-fused rank for the same ruling, showing why fusion beats either leg
   alone.
2. **Semantic query** — a paraphrased question answered by the CRAG
   pipeline with inline citations, e.g. `[Wet IB 2001, Art. 3.16, Lid 2]`.
3. **RBAC block** — the same FIOD-fraud query run as `helpdesk` (0 hits,
   structurally filtered during ANN traversal) and `fiod_investigator`
   (hits) — proves the pre-retrieval filter, not a post-filter.
4. **Cache hit** — the same FAQ asked twice: full-pipeline latency vs.
   cache latency, plus the triggering cosine score.
5. **CRAG fallback / recovery** — an out-of-domain question graded
   `irrelevant` → fallback message, and a deliberately vague one graded
   `ambiguous` → one query rewrite → recovered answer.

## Repo map

```
config.py             single source of truth: models, HNSW/quantization, RBAC_MAP, thresholds
ingest.py              M1 — corpus parsing (front matter + # / ## / ### chunker), embed, Qdrant upsert
retrieve.py            M2 — hybrid prefetch(dense+sparse) -> RRF -> RBAC filter -> cross-encoder rerank
cache.py                M4a — role-scoped Redis semantic cache (cosine >= 0.97)
crag_graph.py           M3 — LangGraph Corrective-RAG (transform -> retrieve -> grade -> generate/rewrite/fallback)
demo.py                 5 CLI scenarios (plain print + perf_counter)
app.py                  FastAPI web layer — serves static/index.html + SSE /api/ask (streaming, TTFT, trace)
static/index.html       single-file chat UI (vanilla JS/CSS, no build step)
eval.py                 M4c — DeepEval Faithfulness + Contextual Precision gate over golden_set.json
golden_set.json         15 Q/A pairs (incl. per-role slice) grounded in corpus/
corpus/                 24 synthetic Dutch tax documents (law articles, rulings, FIOD case files, FAQ)
docker-compose.yml      qdrant + redis:7-alpine, named volumes only
.github/workflows/eval.yml   illustrative CI gate: eval.py must pass before deploy
ARCHITECTURE.md         full 4-module design writeup, cross-referenced to code
```

## Notes

- All embedding/reranking models run as ONNX via `fastembed` — no torch, no
  GPU required.
- `docker-compose.yml` uses **named volumes only**, never a bind mount to
  the repo path — this repo can live under a path containing spaces and
  `&`, which breaks Docker's bind-mount argument parsing.
- Pinned dependencies were verified to install and import cleanly on
  Python 3.14 (`requirements.txt`); if a wheel is ever unavailable for your
  Python version, fall back to `py -3.12 -m venv .venv`.
- Service defaults use `127.0.0.1`, not `localhost`: on Windows,
  `localhost` resolves IPv6 `::1` first and stalls ~2s per connection
  before falling back to IPv4 (measured 2,070ms vs 13ms per Qdrant call).
  Override with `QDRANT_URL`/`REDIS_HOST` env vars if needed.
