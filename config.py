"""Single source of truth for models, infra, RBAC and thresholds.

Every other module imports its constants from here. Nothing else in this
repo should hardcode a model name, a Qdrant/Redis address, or an RBAC rule.
"""

import os
from pathlib import Path

# --- paths ---------------------------------------------------------------
REPO_ROOT = Path(__file__).parent

# ponytail: minimal stdlib .env loader (no python-dotenv dep) — real env vars always win.
_env_file = REPO_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8-sig").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _key, _, _value = _line.partition("=")
        os.environ.setdefault(_key.strip(), _value.strip().strip("'\""))
CORPUS_DIR = REPO_ROOT / "corpus"
GOLDEN_SET_PATH = REPO_ROOT / "golden_set.json"

# --- infra -----------------------------------------------------------------
# 127.0.0.1, NOT localhost: on Windows, `localhost` resolves ::1 (IPv6) first and stalls
# ~2s per connection before falling back to IPv4 — measured 2,070ms vs 13ms per Qdrant call.
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
REDIS_HOST = os.environ.get("REDIS_HOST", "127.0.0.1")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
COLLECTION_NAME = "tax_authority_kb"

# --- Anthropic models --------------------------------------------------
# ponytail: OpenRouter's "Anthropic Skin" endpoint is Messages-API-compatible,
# so the same `anthropic` SDK works unchanged — only base_url/api_key/model
# IDs differ. ANTHROPIC_API_KEY wins if both are set (direct API, cheaper/faster).
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
USE_OPENROUTER = not ANTHROPIC_API_KEY and bool(OPENROUTER_API_KEY)
_MODEL_PREFIX = "anthropic/" if USE_OPENROUTER else ""
GENERATION_MODEL = os.environ.get("GENERATION_MODEL", f"{_MODEL_PREFIX}claude-sonnet-5")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", f"{_MODEL_PREFIX}claude-haiku-4-5")  # grading (CRAG) + eval judging

# --- fastembed models (all ONNX, no torch/GPU) --------------------------
# ponytail: "intfloat/multilingual-e5-small" is NOT in fastembed 0.8.0's
# supported list (verified via TextEmbedding.list_supported_models()) and
# raises ValueError. This model needs no "query: "/"passage: " prefixes
# (unlike the e5 family), so retrieve.py's query_embed()/embed() split stays
# correct with no prefix handling required.
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 384-d, Dutch-capable
DENSE_VECTOR_SIZE = 384
SPARSE_MODEL = "Qdrant/bm25"
# ponytail: swapped from Xenova/ms-marco-MiniLM-L-6-v2 (English-only) to close gap 6 —
# jina-reranker-v2-base-multilingual is fastembed-supported, 1.11GB (<1.5GB budget), and
# actually understands Dutch legal text instead of scoring it via cross-lingual leakage.
# Ceiling: cc-by-nc-4.0 license (non-commercial only) — fine for this demo, would need a
# commercially-licensed multilingual cross-encoder (or a paid license) in production.
RERANKER_MODEL = "jinaai/jina-reranker-v2-base-multilingual"

# --- HNSW / quantization (tuned for legal-recall over build cost) --------
HNSW_M = 32
HNSW_EF_CONSTRUCT = 200
HNSW_EF_SEARCH = 128
QUANTIZATION_QUANTILE = 0.99
QUANTIZATION_ALWAYS_RAM = True
QUERY_OVERSAMPLING = 2.0
QUERY_RESCORE = True

# --- payload fields indexed as keyword for filtering ---------------------
# ponytail: `classification` (via RBAC_MAP) is the only field actually
# filtered on in retrieve.py — that's the enforced access control.
# `roles_allowed` is stored + indexed but reserved for future finer-grained
# per-doc ACLs (e.g. one confidential doc visible to only one named role);
# drop the index if that need never materializes.
PAYLOAD_INDEX_FIELDS = ["classification", "roles_allowed", "wet", "artikel", "ecli"]

# --- hybrid retrieval ------------------------------------------------------
PREFETCH_LIMIT_DENSE = 50
PREFETCH_LIMIT_SPARSE = 50
FUSED_LIMIT = 8  # rerank INPUT candidates (cross-encoder is CPU-bound; output stays RERANK_TOP_K=5)
RERANK_TOP_K = 5

# --- RBAC: role -> allowed classifications (cumulative tiers) -------------
RBAC_MAP = {
    "helpdesk": ["public", "internal"],
    "tax_advisor": ["public", "internal", "confidential"],
    "fiod_investigator": ["public", "internal", "confidential", "fiod_secret"],
}

# --- semantic cache --------------------------------------------------------
CACHE_COSINE_THRESHOLD = 0.97
CACHE_TTL_SECONDS = 24 * 60 * 60  # 24h

# --- CRAG -------------------------------------------------------------------
CRAG_MAX_REWRITES = 1
FALLBACK_MESSAGE = "Cannot answer from available documents — refer to a human tax expert."

# --- eval gates --------------------------------------------------------------
FAITHFULNESS_THRESHOLD = 0.8
CONTEXT_PRECISION_THRESHOLD = 0.7


def require_api_key() -> str:
    """Raise a friendly error if neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set."""
    if not ANTHROPIC_API_KEY and not OPENROUTER_API_KEY:
        raise RuntimeError(
            "Neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set. Set one of them, e.g.\n"
            "  PowerShell:  $env:ANTHROPIC_API_KEY = 'sk-ant-...'\n"
            "  or:          $env:OPENROUTER_API_KEY = 'sk-or-...'\n"
            "before running LLM-backed scenarios."
        )
    return ANTHROPIC_API_KEY or OPENROUTER_API_KEY


def llm_client_kwargs() -> dict:
    """kwargs for anthropic.Anthropic(**...) — direct API if ANTHROPIC_API_KEY is set,
    else OpenRouter's Anthropic-Messages-compatible endpoint."""
    if USE_OPENROUTER:
        return {"api_key": OPENROUTER_API_KEY, "base_url": "https://openrouter.ai/api"}
    return {"api_key": require_api_key()}
