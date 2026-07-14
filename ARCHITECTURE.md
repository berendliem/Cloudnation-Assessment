# Architecture — Enterprise RAG for the Tax Authority

This document answers the four modules of the assessment brief and cites the
exact config values and code that implement each decision. All constants
referenced below live in a single place: `config.py`.

```
                          ┌─────────────────────────┐
                          │        demo.py          │  5 CLI scenarios
                          └───────────┬─────────────┘
                                      │
                     ┌────────────────┼─────────────────┐
                     ▼                ▼                 ▼
              ┌─────────────┐  ┌─────────────┐   ┌──────────────┐
              │  cache.py   │  │crag_graph.py│   │  retrieve.py │
              │ (M4a: role- │  │ (M3: CRAG,  │◄──┤ (M2: hybrid  │
              │ scoped      │  │ LangGraph)  │   │ search+rerank)│
              │ semantic    │  └──────┬──────┘   └──────┬───────┘
              │ cache/Redis)│         │ raw Anthropic SDK│
              └──────┬──────┘         │ (Sonnet/Haiku)   │
                     │                ▼                  ▼
                     │         ┌────────────┐     ┌──────────────┐
                     │         │ Anthropic  │     │   Qdrant     │
                     │         │    API     │     │ (dense+sparse│
                     │         └────────────┘     │  named vecs, │
                     ▼                            │  RBAC filter)│
              ┌─────────────┐                     └──────┬───────┘
              │    Redis    │                            │
              └─────────────┘                     ┌──────┴───────┐
                                                   │  ingest.py   │
                                                   │ (M1: corpus  │
                                                   │  chunker)    │
                                                   └──────┬───────┘
                                                          │
                                                    corpus/*.md
```

## Module 1 — Ingestion & hierarchical chunking (`ingest.py`, `config.py`)

**Chunking unit: 1 chunk = 1 Lid** (the smallest citable unit in Dutch tax
law), with the parent Artikel heading injected into the chunk text so a
chunk reads standalone (`ingest.py#flush_lid`, `ingest.py:83-111`). Front
matter (`doc_id`, `classification`, `roles_allowed`, `wet`, optional `ecli`)
is parsed with plain `str.split(":", 1)` up to the first blank line
(`ingest.py#_parse_front_matter`, `ingest.py:50-61`) — deliberately no
PyYAML dependency for a 3-4 line key:value block. Markdown `#`/`##`/`###`
headers map to document title / Artikel / Lid (`ingest.py:113-131`).

Payload schema per point: `{doc_id, wet, artikel, lid, ecli, classification, roles_allowed, chunk_text, geldig_van, geldig_tot}`. Keyword payload indexes are created on
`classification, roles_allowed, wet, artikel, ecli` (`config.py` —
`PAYLOAD_INDEX_FIELDS`) so RBAC and citation-metadata filters are O(log n)
rather than full scans.

**Temporal validity (historical vs. current legislation).** Front matter may
carry optional `geldig_van`/`geldig_tot` (ISO dates); when absent,
`ingest.py` defaults them to `0001-01-01`/`9999-12-31`
(`ingest.py#_DEFAULT_GELDIG_VAN/_DEFAULT_GELDIG_TOT`) so every point always
has both fields and `retrieve.py`'s filter stays two plain range conditions
rather than an `IsEmpty` branch. Values are converted to RFC3339
(`ingest.py#_to_rfc3339`) and indexed as `PayloadSchemaType.DATETIME`
(`ingest.py:run_ingest`) so `retrieve.rbac_filter`'s `geldig_van <= as_of <=
geldig_tot` range conditions (`retrieve.py:73-82`) are O(log n) too.
`corpus/wet_ib2001_art3_114_oud.md` is a deliberately expired version
(`geldig_tot: 2020-12-31`) of `wet_ib2001_art3_114.md`
(`geldig_van: 2001-01-01`) demonstrating that a query at today's default
`as_of` never surfaces the superseded text, while `as_of="2020-06-01"`
does (`test_rbac.py#test_temporal_filter_*`). A second temporal pair,
`wet_ib2001_art3_15_reiskosten_oud.md` (€0,19/km, `geldig_tot: 2022-12-31`)
vs. the current `wet_ib2001_art3_15_reiskosten.md` (€0,23/km,
`geldig_van: 2023-01-01`), is fully reachable end-to-end: `as_of` now
threads from `POST /api/ask` (`app.py`, validated with
`datetime.date.fromisoformat`, 400 on a malformed value) through
`crag_graph.answer_query`/`run_control_loop` → `CragState["as_of"]` →
`retrieve_node` → `retrieve.hybrid_search(..., as_of=...)`, not just
reachable from `retrieve.py` directly as before.

**Case-law chunking.** `ecli_hof_2023_reiskosten.md` and
`ecli_hr_2022_zorgkosten.md` (and the original `ecli_*` files) use
`## Rechtsoverweging N` / `### Lid N` headings instead of `## Artikel N`.
`ingest.py`'s heading parser is generic — it treats whatever text follows
`## `/`### ` as the artikel/lid label without requiring the literal word
"Artikel" — so court rulings get their domain-correct chunking unit
(one Rechtsoverweging paragraph per chunk) via a content convention, with
zero parser changes.

**Vector DB scale reasoning (20M chunks).** A named dense vector at 384-d
fp32 is `384 * 4 = 1536` bytes/chunk; at 20,000,000 chunks that's
**≈30.7 GB** just for dense vectors, before HNSW graph overhead (~1.1-1.5x)
or the sparse index. Scalar int8 quantization (`config.py` —
`QUANTIZATION_QUANTILE=0.99`, `QUANTIZATION_ALWAYS_RAM=True`) stores 1 byte
per dimension instead of 4, cutting that to **≈7.5 GB**, small enough to
pin fully in RAM (`always_ram=True`) even on a mid-size node, while the
original fp32 vectors stay on disk for rescoring. Query-time
`oversampling=2.0, rescore=True` (`config.py`) pulls 2x candidates from the
cheap int8 index and rescores the top set against full-precision vectors,
recovering most of the recall lost to quantization at a fraction of the
memory cost — the standard int8-quantization trade for legal search where
100% recall on the true top-k matters more than avoiding one rescore pass.

`m=32, ef_construct=200` (`config.py`) is a deliberately recall-heavy HNSW
build: more graph edges and a wider construction beam cost more indexing
time and memory, but for legal documents a missed citation is worse than a
slower nightly re-index. Search-time `hnsw_ef=128` (`config.py` —
`HNSW_EF_SEARCH`) is likewise tuned for recall over raw QPS.

## Module 2 — Hybrid retrieval + reranking (`retrieve.py`)

`hybrid_search()` (`retrieve.py:91-143`) issues one `query_points` call with
two `Prefetch` legs — dense (multilingual MiniLM, `config.DENSE_MODEL`,
cosine, limit 50) and sparse (BM25, limit 50) — fused with
`FusionQuery(fusion=Fusion.RRF)`
(`retrieve.py:138`, `config.py` — `PREFETCH_LIMIT_DENSE/SPARSE=50`,
`FUSED_LIMIT=8`).

**Why RRF over a weighted alpha blend.** BM25 scores and cosine similarity
live on incomparable scales (unbounded term-frequency score vs. `[-1, 1]`)
and that scale drifts as the corpus grows or the embedding model changes —
an alpha-weighted sum needs continuous re-tuning to avoid one leg silently
dominating. RRF instead fuses on *rank position* (`1/(k+rank)`), which is
scale-free: an exact ECLI number ranked #1 by sparse and a paraphrased
question ranked #1 by dense both surface near the top of the fused list
without any tuning knob. Demo scenario 1 (`demo.py#scenario_1_ecli_exact_lookup`)
prints dense-rank vs. sparse-rank vs. RRF-fused-rank side by side for
exactly this reason.

The fused top 8 (`FUSED_LIMIT`) is reranked by a cross-encoder
(`jinaai/jina-reranker-v2-base-multilingual` via fastembed
`TextCrossEncoder`, `retrieve.py:54-60,146`) down to the **top 5**
(`RERANK_TOP_K`) that reach the LLM — first-stage retrieval optimizes
recall cheaply over a wide net, reranking optimizes precision expensively
over a narrow one. (Rerank-input was cut from 20 to 8 to shrink the CPU
cross-encoder's dominant cold-path cost; rerank-output stays 5.) Swapped
from the original `Xenova/ms-marco-MiniLM-L-6-v2` (English-trained) to
close the Dutch-rerank gap: `jina-reranker-v2-base-multilingual` is
fastembed-supported, 1.11GB (checked via
`TextCrossEncoder.list_supported_models()`, within the ≲1.5GB demo budget),
and actually scores Dutch legal text on its merits instead of via
cross-lingual leakage from an English-only training set. Tradeoff: its
license is `cc-by-nc-4.0` (non-commercial) — fine for this assessment demo,
but production would need a commercially-licensed multilingual
cross-encoder (or a paid license) instead.

**Dense embedder — same scrutiny, different verdict.** The dense model
(`paraphrase-multilingual-MiniLM-L12-v2`, `config.py#DENSE_MODEL`) does
**not** share the old reranker's English-only flaw — it is genuinely
multilingual and scores Dutch on its merits. Its real trade-off is size:
a 384-d paraphrase-tier model, kept deliberately for demo speed/memory.
The production swap is `bge-m3`/`multilingual-e5-large` (1024-d), which
multiplies Module 1's sizing math ×2.67: ≈81.9 GB fp32 / ≈20.5 GB int8 at
20M chunks (see "Production hardening" below).

**RBAC as a pre-retrieval filter (`retrieve.py#rbac_filter`,
`retrieve.py:63-83`).** The same `Filter(must=[FieldCondition("classification", MatchAny(allowed))])` built from `config.RBAC_MAP` is passed into the dense
prefetch, the sparse prefetch, *and* the outer `query_points` call
(`retrieve.py:120,134,139`). Qdrant applies payload filters during HNSW
graph traversal, not after it returns candidates — a `fiod_secret` chunk is
**structurally unreachable** for a `helpdesk` query; there is no
post-processing step in application code that could be skipped, disabled,
or bypassed by a bug — **for any code path that goes through `retrieve.py`**.
This is a mathematical guarantee of the *application layer*, not an
access-control convention: the graph edges leading only to disallowed nodes
are never traversed, so those chunks cannot appear in the candidate set at
any stage, regardless of similarity score. It does **not** extend to
whoever can reach the Qdrant/Redis ports directly — that boundary is a
perimeter control, not this filter: in this demo it's the localhost-only
port bindings in `docker-compose.yml`; in production it's Qdrant API-key
auth / Redis `requirepass` plus network policy (no public exposure of
either port). Demo scenario 3 (`demo.py#scenario_3_rbac_block`) proves the
application-layer guarantee with the same FIOD-fraud query under two roles:
`helpdesk` → 0 hits, `fiod_investigator` → hits. If physical isolation is
required, migration is a collection split per security tier, not a
redesign — filter logic stays identical.

**`role` is caller-supplied in this demo — this is a known gap, not an
oversight.** Every function in `retrieve.py` and `cache.py` takes `role: str` as a plain argument trusted at face value; `demo.py` and `eval.py`
pass it in directly. Production must resolve `role` server-side from a
verified identity (JWT claim or session lookup), never accept it as a
request parameter — otherwise the pre-retrieval filter correctly enforces
RBAC for whatever role it's given, but a caller could simply claim to be
`fiod_investigator`.

## Module 3 — Corrective RAG / agentic control (`crag_graph.py`)

A `LangGraph` `StateGraph` over a plain `TypedDict` state
(`crag_graph.py#CragState`, `crag_graph.py:36-52`) — no LangChain wrappers;
every LLM call goes through the raw `anthropic` SDK
(`crag_graph.py#_forced_tool_call`, `crag_graph.py:107-120`).

1. **`transform_query`** (Haiku, `config.JUDGE_MODEL`) decomposes a
   possibly multi-part question into sub-questions and optionally drafts a
   HyDE passage, via a forced `tool_use` call (`DECOMPOSE_TOOL`,
   `crag_graph.py:72-91`). The HyDE passage is applied **only to the dense
   leg** of the first sub-question's retrieval
   (`crag_graph.py#retrieve_node`, `crag_graph.py:164-189`,
   `retrieve.py#hybrid_search` — `dense_query_override` param,
   `retrieve.py:95,110`); the sparse (BM25) leg always searches the raw
   query so exact statute numbers and ECLI ids still match verbatim — HyDE
   helps semantic recall but must never dilute exact-match precision.
2. **`retrieve`** calls M2's `hybrid_search` + `rerank` per sub-question,
   merges candidates, and reranks the union against the *original* query
   (`crag_graph.py:164-189`).
3. **`grade`** (Haiku, forced `tool_use` JSON `{relevance, reason}` —
   `GRADE_TOOL`, `crag_graph.py:93-104`) classifies the retrieved context as
   `relevant | ambiguous | irrelevant`.
4. Routing (`crag_graph.py#_route_after_grade`, `crag_graph.py:298-304`):
   `relevant` → **`generate`** (Sonnet, `config.GENERATION_MODEL`, answers
   *only* from the provided context, inline citations like
   `[Wet IB 2001, Art. 3.16, Lid 2]` built from payload metadata via
   `retrieve.format_citation`, `crag_graph.py:265-274`); `ambiguous` →
   **`rewrite_query`** then back to `retrieve` (capped at
   `config.CRAG_MAX_REWRITES=1` retry, `crag_graph.py:277-291`);
   `irrelevant` or retries exhausted → **`fallback`**, which always returns
   `config.FALLBACK_MESSAGE` — "Cannot answer from available documents —
   refer to a human tax expert." A hard-coded, uneditable refusal string is
   the deliberate choice here: an LLM-composed refusal risks leaking
   partial, unverified content; a fixed string cannot.

Demo scenario 5 (`demo.py#scenario_5_crag_fallback_and_rewrite`) exercises
both branches: an out-of-domain question (→ `irrelevant` → fallback) and a
deliberately vague one (→ `ambiguous` → one rewrite → recovery).

**Citation-grounding verifier (zero-hallucination).** `verify_citations`
(`crag_graph.py#verify_citations`) diffs every inline `[...]` citation in
the generated answer (matched with the shared `CITATION_RE`, also imported
by `app.py`) against the set of citations actually returned by
`retrieve.format_citation` in `state["retrieved"]`. `generate_node` never
rewrites or appends anything to `answer` itself — an in-band warning suffix
would read as an unsupported claim to `eval.py`'s DeepEval
`FaithfulnessMetric` judge — it only returns the unverifiable list
structurally as `citation_warnings` (also surfaced through
`answer_query()`'s return dict). `app.py`'s streaming path runs the same
check after the stream completes, surfaces it as `unverified_citations` in
the `done` SSE event, and skips `cache.store` so a possibly-hallucinated
answer is never served from the 24h cache.

## Module 4 — Ops: semantic cache, RBAC, CI eval

**Semantic cache (`cache.py`).** Plain `redis:7-alpine`, no RediSearch —
at toy/demo scale a linear cosine scan over a role's bucket is simpler and
fast enough (`cache.py#lookup`, `cache.py:91-129`). Two lookup paths: an
O(1) exact-key hit via `sha1(normalized_query)`
(`cache.py#_exact_key`, `cache.py:52-54`) for verbatim repeats, and a
semantic path comparing the query's dense embedding against every cached
embedding **for that role only** — keys are `cache:{lang}:{role}:{as_of_seg}:...`
(`cache.py:_exact_key`/`_bucket_key`) so a `tax_advisor`-tier cached answer can
never be served to a `helpdesk` query even if the questions are near-identical
paraphrases; RBAC scoping is enforced at the cache layer exactly as it is
at the retrieval layer, not bolted on afterward. The `as_of_seg` segment
(`"current"` when `as_of` is None, else the validated ISO date) scopes the
cache the same way as `retrieve.py`'s temporal filter, so a cached answer
under today's €0,23/km reiskosten tarief is never served for
`as_of="2022-06-01"`'s €0,19/km regime, or vice versa
(`test_rbac.py#test_cache_is_scoped_by_as_of`).

**Why cosine ≥ 0.97 (`config.CACHE_COSINE_THRESHOLD`).** This is
deliberately stricter than a typical FAQ-bot threshold (~0.85-0.90). A tax
answer that states a percentage, a euro amount, or an article number is
either exactly right or actively wrong — there is no "close enough" for a
number. A false cache hit that serves last year's threshold or the wrong
percentage costs far more (audit exposure, taxpayer harm) than the latency
of an unnecessary cache miss triggering a fresh, correct pipeline run. 0.97
restricts hits to near-exact paraphrases, not "same topic" questions. Demo
scenario 4 (`demo.py#scenario_4_cache_hit`) prints the triggering cosine
score alongside full-pipeline vs. cache latency.

**RBAC leak test in CI (`test_rbac.py`).** A cheap `pytest` suite asserts
`retrieve.hybrid_search`/`retrieve.search` never return a `confidential` or
`fiod_secret` chunk to a `helpdesk` query, that `retrieve.rbac_filter` and
`cache._validate_role` (via `cache.lookup`) both raise `ValueError` on an
unknown role (the latter before any Redis connection is made), and that the
temporal filter excludes/includes the expired
`wet_ib2001_art3_114_oud` doc by `as_of`. Wired into
`.github/workflows/eval.yml` as `python -m pytest test_rbac.py -v`
immediately after `ingest.py` and before `eval.py` — a fast, deterministic
access-control regression fails the build before the slower LLM-judged
eval gate runs.

**CI eval gate (`eval.py`, `.github/workflows/eval.yml`).** DeepEval's
`FaithfulnessMetric` and `ContextualPrecisionMetric` run against
`golden_set.json` (15 items) using a **custom `DeepEvalBaseLLM` wrapper**
around the `anthropic` SDK (`eval.py#AnthropicJudge`, `eval.py:21-76`) so
grading uses Haiku, not an OpenAI key — chosen over Ragas specifically to
avoid pulling in `langchain`/`datasets`/`langchain_openai` for a ~20-line
wrapper. Gates: **faithfulness ≥ 0.8** (`config.FAITHFULNESS_THRESHOLD`) —
strict, because a hallucinated tax figure is the single worst failure mode
this system can produce; **context precision ≥ 0.7**
(`config.CONTEXT_PRECISION_THRESHOLD`) — retrieval quality, looser because
a slightly noisy-but-still-correct context set is recoverable, a
hallucination is not. `eval.py:main` prints per-item scores and
`sys.exit(1)`s below either gate; the CI workflow wires this as a required
check before any `deploy` job (`needs: eval`).

**Per-role eval slice.** Golden items may carry an optional `"role"` field
(`eval.py#build_test_case`, default `fiod_investigator`); most items still
run against the all-tiers role so eval measures pipeline quality, not RBAC,
but a `confidential` grensarbeiders item runs as `tax_advisor` and one item
runs as `helpdesk` against a FIOD-only question, expecting
`config.FALLBACK_MESSAGE` verbatim. Since `ContextualPrecisionMetric`
requires a non-empty `retrieval_context`, `eval.py:main` skips that metric
for empty-retrieval (fallback) items and instead scores faithfulness as
`1.0` if the answer equals `FALLBACK_MESSAGE` exactly, `0.0` otherwise —
printed as a "scored as fallback item" line rather than silently omitted.

## TTFT budget (<1.5s target, warm caches/models)

| Stage                                     | Budget                         | Where                                                                                    |
| ----------------------------------------- | ------------------------------ | ---------------------------------------------------------------------------------------- |
| Cache exact/semantic lookup               | ~20-50ms                       | `cache.py` (Redis round-trip + numpy cosine over a small bucket)                       |
| Query embed (dense+sparse)                | ~30-60ms                       | ONNX runtime, CPU, multilingual MiniLM (384-d) + BM25                                    |
| Qdrant hybrid query (prefetch×2 + RRF)   | ~30-80ms                       | int8-quantized HNSW,`hnsw_ef=128`, RBAC filter applied in-graph                        |
| Cross-encoder rerank (8→5)               | ~50-150ms                      | `jinaai/jina-reranker-v2-base-multilingual`, CPU ONNX, batch of 8                      |
| CRAG grade (Haiku, forced tool_use)       | ~300-500ms                     | single short JSON-only call                                                              |
| Generate (Sonnet, streamed)               | time-to-first-token ~400-700ms | rest of the answer streams after TTFT                                                    |
| **Total to first generation token** | **~0.9-1.5s**            | cache hit skips embed/Qdrant/rerank/grade entirely and returns in the ~20-50ms row alone |

The cache is the main lever for staying under budget on repeated FAQ-style
traffic; for novel questions, the grade step is the biggest single
non-generation cost because it's a blocking round trip before any tokens
can stream — collapsing grade+decompose into fewer, cheaper Haiku calls is
the first place to optimize if the budget is missed in practice.

### Measured on this demo (2026-07-13, warm models, CPU-only ONNX, OpenRouter routing)

| Stage                                        | Measured           | Budget       |
| -------------------------------------------- | ------------------ | ------------ |
| Cache hit — full answer served               | **10 ms**          | 20–50 ms     |
| Query embed (dense, warm median of 5)        | 79 ms              | 30–60 ms     |
| Qdrant hybrid query (prefetch×2 + RRF + RBAC)| 128 ms             | 30–80 ms     |
| Cross-encoder rerank, 8 candidates (CPU)     | ~2,000 ms          | 50–150 ms    |
| CRAG grade (Haiku via OpenRouter)            | ~2,900 ms          | 300–500 ms   |
| First generation token (Sonnet via OpenRouter)| ~2,400 ms         | 400–700 ms   |
| **Cache-miss TTFT end-to-end (3 runs)**      | **10.9–12.8 s**    | **<1.5 s**   |

The gap is infrastructure, not architecture: the reranker runs CPU-only
ONNX here (production: GPU, 50–150 ms), and every LLM call crosses the
OpenRouter proxy (production: direct, colocated API). The cheap stages —
cache, embed, hybrid query with RBAC in-graph — all land at or near
budget. Measuring also uncovered a hidden flat **+2 s per service
connection**: Windows resolves `localhost` to IPv6 `::1` first and stalls
before falling back to IPv4 (measured 2,070 ms vs 13 ms per Qdrant call) —
fixed by defaulting `QDRANT_URL`/`REDIS_HOST` to `127.0.0.1` in
`config.py`.

**The CRAG retry path intentionally exceeds the TTFT budget.** When the
grader returns `ambiguous`, the rewrite→retrieve→grade retry roughly
doubles pre-generation latency — for accuracy-critical queries,
correctness wins over the budget, and the user sees it as a status update
(grade + rewrite count in the SSE trace panel before tokens stream), never
as unexplained silence.

## Production hardening not built into this demo (explicitly out of scope)

- `intfloat/multilingual-e5-large` instead of the current MiniLM for
  production recall (`config.py#DENSE_MODEL` is the single line to change;
  note e5 models need manual `"query: "`/`"passage: "` text prefixes before
  embedding, which the current MiniLM model does not require).
- Real multi-tenant auth (this demo takes `role` as a plain string argument
  everywhere `role: str` appears; production would resolve it from a
  verified session/JWT, not a caller-supplied value).
- Redis-backed cache eviction/sizing policy beyond TTL — at real traffic
  volume the per-role bucket scan needs a cap or a real vector index
  (RediSearch/pgvector) once buckets grow past a few thousand entries.
- Incremental ingestion / re-embedding on corpus updates — `ingest.py`
  currently `recreate_collection`s from scratch.
- `golden_set.json` has 15 items and now includes a per-role slice — still
  small next to a production-scale golden set, which additionally needs a
  context-recall metric alongside faithfulness/context-precision and a
  materially larger sample per classification tier.
