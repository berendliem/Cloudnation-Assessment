"""M4b: RBAC leak tests. Requires live Qdrant with the corpus ingested (`docker compose up -d
&& python ingest.py`) for the retrieval tests; the unknown-role tests need neither Qdrant nor
Redis since validation happens before any client connects (see retrieve.rbac_filter,
cache._validate_role). The cache test requires live Redis."""

import pytest

import cache
import retrieve

DISALLOWED_FOR_HELPDESK = {"confidential", "fiod_secret"}


def test_hybrid_search_never_leaks_confidential_to_helpdesk():
    points = retrieve.hybrid_search("FIOD fraudeonderzoek casus", "helpdesk")
    leaked = [p for p in points if p.payload["classification"] in DISALLOWED_FOR_HELPDESK]
    assert len(leaked) == 0


def test_search_never_leaks_confidential_to_helpdesk():
    results = retrieve.search("FIOD fraudeonderzoek casus", "helpdesk")
    leaked = [r for r in results if r.payload["classification"] in DISALLOWED_FOR_HELPDESK]
    assert len(leaked) == 0


def test_rbac_filter_rejects_unknown_role():
    with pytest.raises(ValueError):
        retrieve.rbac_filter("unknown_role")


def test_cache_rejects_unknown_role_without_touching_redis():
    # _validate_role runs before _get_redis_client() in cache.lookup, so this raises
    # even with no Redis running.
    with pytest.raises(ValueError):
        cache.lookup("any query", "unknown_role")


def test_temporal_filter_excludes_expired_document_by_default():
    points = retrieve.hybrid_search("monumentenpand aftrek oude tekst", "tax_advisor", limit=20)
    doc_ids = {p.payload["doc_id"] for p in points}
    assert "wet_ib2001_art3_114_oud" not in doc_ids


def test_temporal_filter_includes_expired_document_with_as_of():
    points = retrieve.hybrid_search(
        "monumentenpand aftrek oude tekst", "tax_advisor", limit=20, as_of="2020-06-01"
    )
    doc_ids = {p.payload["doc_id"] for p in points}
    assert "wet_ib2001_art3_114_oud" in doc_ids


def test_hybrid_search_never_leaks_confidential_grensarbeiders_memo_to_helpdesk():
    points = retrieve.hybrid_search("werkruimteaftrek grensarbeiders buitenlandse werkgever", "helpdesk")
    leaked = [p for p in points if p.payload["classification"] in DISALLOWED_FOR_HELPDESK]
    assert len(leaked) == 0


def test_temporal_filter_reiskosten_pair_switches_on_as_of():
    # Default as_of (today): current €0,23 doc is valid, the €0,19 _oud doc has expired.
    default_points = retrieve.hybrid_search("aftrek kilometer woon-werkverkeer eigen auto", "tax_advisor", limit=20)
    default_doc_ids = {p.payload["doc_id"] for p in default_points}
    assert "wet_ib2001_art3_15_reiskosten_oud" not in default_doc_ids

    # as_of in the old regime's validity window: the _oud doc is reachable, the current
    # doc's geldig_van (2023-01-01) excludes it.
    old_points = retrieve.hybrid_search(
        "aftrek kilometer woon-werkverkeer eigen auto", "tax_advisor", limit=20, as_of="2022-06-01"
    )
    old_doc_ids = {p.payload["doc_id"] for p in old_points}
    assert "wet_ib2001_art3_15_reiskosten_oud" in old_doc_ids
    assert "wet_ib2001_art3_15_reiskosten" not in old_doc_ids


def test_cache_is_scoped_by_as_of():
    # Unique, fixed query string: repeated runs just overwrite this test's own key
    # (setex), no cross-test/rerun collision. Real embeddings are 384-d
    # (config.DENSE_VECTOR_SIZE); this toy 2-d one must never leak into a shared bucket
    # a live app query could also read — clean up in finally regardless of assertion outcome.
    query = "__test_cache_as_of_scoping__ kilometervergoeding"
    role = "tax_advisor"
    client = cache._get_redis_client()
    keys_to_clean = [
        cache._exact_key(role, query, "nl", None),
        cache._exact_key(role, query, "nl", "2022-06-01"),
        cache._bucket_key(role, "nl", None),
    ]
    try:
        cache.store(query, role, "answer valid under current law (€0,23/km)", embedding=[1.0, 0.0], as_of=None)

        hit_current, _ = cache.lookup(query, role, as_of=None)
        assert hit_current == "answer valid under current law (€0,23/km)"

        hit_2022, _ = cache.lookup(query, role, as_of="2022-06-01")
        assert hit_2022 is None
    finally:
        client.delete(*keys_to_clean)
