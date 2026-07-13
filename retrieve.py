"""M2: hybrid retrieval — dense+sparse prefetch -> RRF fusion -> RBAC filter -> rerank.

RBAC is enforced as a Qdrant `Filter` passed into `query_points` (and into each
prefetch leg, belt-and-braces), so disallowed documents are structurally
unreachable during ANN traversal — not filtered out after the fact in app code.
"""

import datetime
import sys

import config

_dense_model = None
_sparse_model = None
_reranker = None
_qdrant_client = None


def _get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient

        _qdrant_client = QdrantClient(url=config.QDRANT_URL)
        try:
            _qdrant_client.get_collections()
        except Exception:
            print(
                f"Could not connect to Qdrant at {config.QDRANT_URL}.\n"
                "Run `docker compose up -d` and try again."
            )
            sys.exit(1)
    return _qdrant_client


def _get_dense_model():
    global _dense_model
    if _dense_model is None:
        from fastembed import TextEmbedding

        _dense_model = TextEmbedding(model_name=config.DENSE_MODEL)
    return _dense_model


def _get_sparse_model():
    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding

        _sparse_model = SparseTextEmbedding(model_name=config.SPARSE_MODEL)
    return _sparse_model


def _get_reranker():
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _reranker = TextCrossEncoder(model_name=config.RERANKER_MODEL)
    return _reranker


def rbac_filter(role: str, as_of: str = None):
    """Build the Qdrant Filter that scopes every query to a role's allowed classifications AND
    to documents valid on `as_of` (default: today) — every point has geldig_van/geldig_tot
    (ingest.py defaults them to 0001-01-01/9999-12-31), so this is always two plain range
    conditions, no IsEmpty branch needed."""
    from qdrant_client import models

    allowed = config.RBAC_MAP.get(role)
    if not allowed:
        raise ValueError(f"Unknown role '{role}'. Known roles: {list(config.RBAC_MAP)}")
    if as_of is not None:
        # fail closed on malformed input instead of trusting qdrant_client/Qdrant to reject it
        datetime.date.fromisoformat(as_of)
    as_of_rfc3339 = f"{as_of or datetime.date.today().isoformat()}T00:00:00Z"
    return models.Filter(
        must=[
            models.FieldCondition(key="classification", match=models.MatchAny(any=allowed)),
            models.FieldCondition(key="geldig_van", range=models.DatetimeRange(lte=as_of_rfc3339)),
            models.FieldCondition(key="geldig_tot", range=models.DatetimeRange(gte=as_of_rfc3339)),
        ]
    )


def embed_query(query_text: str) -> list:
    """Dense query embedding (paraphrase-multilingual-MiniLM), shared with cache.py so cache similarity lives in the same vector space."""
    return list(_get_dense_model().query_embed(query_text))[0].tolist()


def hybrid_search(
    query_text: str,
    role: str,
    limit: int = config.FUSED_LIMIT,
    dense_query_override: str = None,
    as_of: str = None,
):
    """Dense+sparse prefetch -> RRF fusion, scoped to `role` via RBAC filter. Returns fused points (no rerank).

    `dense_query_override` lets CRAG's HyDE step embed a hypothetical passage
    on the dense leg while the sparse (BM25) leg keeps searching on the raw
    query text — exact terms/citations still match verbatim.

    `as_of` (ISO date, default today) scopes results to documents valid on that date —
    see rbac_filter's geldig_van/geldig_tot range conditions.
    """
    from qdrant_client import models

    client = _get_qdrant_client()
    dense_vec = list(_get_dense_model().query_embed(dense_query_override or query_text))[0]
    sparse_vec = list(_get_sparse_model().query_embed(query_text))[0]
    role_filter = rbac_filter(role, as_of)

    result = client.query_points(
        collection_name=config.COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=dense_vec.tolist(),
                using="dense",
                filter=role_filter,
                limit=config.PREFETCH_LIMIT_DENSE,
                params=models.SearchParams(
                    hnsw_ef=config.HNSW_EF_SEARCH,
                    quantization=models.QuantizationSearchParams(
                        oversampling=config.QUERY_OVERSAMPLING, rescore=config.QUERY_RESCORE
                    ),
                ),
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices.tolist(), values=sparse_vec.values.tolist()
                ),
                using="sparse",
                filter=role_filter,
                limit=config.PREFETCH_LIMIT_SPARSE,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=role_filter,
        limit=limit,
        with_payload=True,
    )
    return result.points


def rerank(query_text: str, points: list, top_k: int = config.RERANK_TOP_K):
    """Cross-encoder rerank of fused candidates, keep top_k."""
    if not points:
        return []
    reranker = _get_reranker()
    documents = [p.payload["chunk_text"] for p in points]
    scores = list(reranker.rerank(query_text, documents))
    ranked = sorted(zip(points, scores), key=lambda pair: pair[1], reverse=True)
    return [p for p, _ in ranked[:top_k]]


def search(query_text: str, role: str, top_k: int = config.RERANK_TOP_K):
    """Full M2 pipeline: hybrid fused retrieval -> rerank -> top_k. This is what CRAG's retrieve node calls."""
    fused = hybrid_search(query_text, role)
    return rerank(query_text, fused, top_k)


def dense_only_rank(query_text: str, role: str, target_doc_id: str, limit: int = 50):
    """Debug helper for demo scenario 1: rank of target_doc_id in a dense-only search."""
    from qdrant_client import models

    client = _get_qdrant_client()
    dense_vec = list(_get_dense_model().query_embed(query_text))[0]
    result = client.query_points(
        collection_name=config.COLLECTION_NAME,
        query=dense_vec.tolist(),
        using="dense",
        query_filter=rbac_filter(role),
        limit=limit,
        with_payload=True,
    )
    for i, point in enumerate(result.points, start=1):
        if point.payload.get("doc_id") == target_doc_id:
            return i
    return None


def sparse_only_rank(query_text: str, role: str, target_doc_id: str, limit: int = 50):
    """Debug helper for demo scenario 1: rank of target_doc_id in a sparse-only (BM25) search."""
    from qdrant_client import models

    client = _get_qdrant_client()
    sparse_vec = list(_get_sparse_model().query_embed(query_text))[0]
    result = client.query_points(
        collection_name=config.COLLECTION_NAME,
        query=models.SparseVector(indices=sparse_vec.indices.tolist(), values=sparse_vec.values.tolist()),
        using="sparse",
        query_filter=rbac_filter(role),
        limit=limit,
        with_payload=True,
    )
    for i, point in enumerate(result.points, start=1):
        if point.payload.get("doc_id") == target_doc_id:
            return i
    return None


def fused_rank(query_text: str, role: str, target_doc_id: str, limit: int = 20):
    """Debug helper for demo scenario 1: rank of target_doc_id after RRF fusion."""
    points = hybrid_search(query_text, role, limit=limit)
    for i, point in enumerate(points, start=1):
        if point.payload.get("doc_id") == target_doc_id:
            return i
    return None


def format_citation(payload: dict) -> str:
    """Build an inline citation like [Wet IB 2001, Art. 3.16, Lid 2] from chunk payload metadata."""
    wet = payload.get("wet", "")
    artikel = payload.get("artikel", "")
    lid = payload.get("lid", "")
    return f"[{wet}, Art. {artikel}, Lid {lid}]"
