"""M4a: role-scoped semantic cache over Redis.

Each role gets its own bucket (`cache:{lang}:{role}:{as_of_seg}:bucket`) holding a JSON
list of {query, embedding, answer} entries — role-scoped so a privileged answer can
never leak to a lower-privileged role via the cache. Exact-key lookup
(`cache:{lang}:{role}:{as_of_seg}:exact:{sha1}`) is O(1) for repeated identical queries;
the semantic path does a linear cosine scan over the role's bucket, which is
fine at toy/demo scale (no RediSearch/vector index needed here). `as_of_seg` is
`"current"` when `as_of` is None, else the validated ISO date — so a cache entry
answered under one `as_of` (e.g. the current €0,23/km reiskosten tarief) can never be
served for a different `as_of` (e.g. "2022-06-01", the old €0,19/km regime), the same
way `retrieve.py`'s temporal filter scopes retrieval itself.
"""

import datetime
import hashlib
import json
import sys

import numpy as np

import config

_redis_client = None


def _get_redis_client():
    global _redis_client
    if _redis_client is None:
        import redis

        _redis_client = redis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, decode_responses=True)
        try:
            _redis_client.ping()
        except Exception:
            print(
                f"Could not connect to Redis at {config.REDIS_HOST}:{config.REDIS_PORT}.\n"
                "Run `docker compose up -d` and try again."
            )
            sys.exit(1)
    return _redis_client


def _normalize(query_text: str) -> str:
    return " ".join(query_text.strip().lower().split())


def _as_of_segment(as_of: str = None) -> str:
    return "current" if as_of is None else as_of


def _exact_key(role: str, query_text: str, lang: str = "nl", as_of: str = None) -> str:
    digest = hashlib.sha1(_normalize(query_text).encode("utf-8")).hexdigest()
    return f"cache:{lang}:{role}:{_as_of_segment(as_of)}:exact:{digest}"


def _bucket_key(role: str, lang: str = "nl", as_of: str = None) -> str:
    return f"cache:{lang}:{role}:{_as_of_segment(as_of)}:bucket"


def _validate_role(role: str) -> None:
    """Fail closed on unknown roles, same as retrieve.rbac_filter — an unrecognized role must never
    silently read or write a cache bucket."""
    if role not in config.RBAC_MAP:
        raise ValueError(f"Unknown role '{role}'. Known roles: {list(config.RBAC_MAP)}")


def _validate_lang(lang: str) -> None:
    """Fail closed on unknown languages — the lang scopes the cache key, so an unvalidated value
    would silently create/read arbitrary cache:{lang}:... namespaces. Don't rely on the web layer
    alone for this invariant (mirrors _validate_role)."""
    if lang not in ("nl", "en"):
        raise ValueError(f"Unknown lang '{lang}'. Supported: nl, en")


def _validate_as_of(as_of: str = None) -> None:
    """Fail closed on a malformed as_of — it scopes the cache key same as role/lang, so an
    unvalidated value would silently create/read an arbitrary cache:...:{as_of_seg}:... namespace."""
    if as_of is not None:
        datetime.date.fromisoformat(as_of)


def cosine(a: list, b: list) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def lookup(query_text: str, role: str, embedding: list = None, lang: str = "nl", as_of: str = None):
    """Return (answer, cosine_score) on hit, else (None, best_cosine_seen).

    lang scopes the cache namespace (cache:{lang}:{role}:...): the dense model is
    multilingual, so an EN and NL paraphrase of the same question can exceed the
    cosine threshold — without lang-scoping an EN question could be served a
    cached NL answer (or vice versa). as_of scopes it further (see module docstring)
    so a cached answer for one point in time is never served for another."""
    _validate_role(role)
    _validate_lang(lang)
    _validate_as_of(as_of)
    client = _get_redis_client()

    exact_hit = client.get(_exact_key(role, query_text, lang, as_of))
    if exact_hit is not None:
        return exact_hit, 1.0

    if embedding is None:
        return None, 0.0

    raw_entries = client.get(_bucket_key(role, lang, as_of))
    if not raw_entries:
        return None, 0.0

    entries = json.loads(raw_entries)
    best_score, best_answer = 0.0, None
    for entry in entries:
        # ponytail: a malformed/wrong-dimension entry (e.g. a bad write, or a model swap that
        # changes DENSE_VECTOR_SIZE) must never crash every lookup sharing its bucket — np.dot
        # raises ValueError on a shape mismatch. Skip that one entry instead of the whole scan.
        if len(entry["embedding"]) != len(embedding):
            continue
        score = cosine(embedding, entry["embedding"])
        if score > best_score:
            best_score, best_answer = score, entry["answer"]

    if best_score >= config.CACHE_COSINE_THRESHOLD:
        return best_answer, best_score
    return None, best_score


def store(query_text: str, role: str, answer: str, embedding: list, lang: str = "nl", as_of: str = None) -> None:
    _validate_role(role)
    _validate_lang(lang)
    _validate_as_of(as_of)
    client = _get_redis_client()
    client.setex(_exact_key(role, query_text, lang, as_of), config.CACHE_TTL_SECONDS, answer)

    # ponytail: read-modify-write race on the bucket — two concurrent stores can clobber each
    # other's entry. Fine for a single-writer demo; production needs Redis WATCH/MULTI or a
    # Lua script for atomic append, or switch to RediSearch and upsert per-entry keys.
    bucket_key = _bucket_key(role, lang, as_of)
    raw_entries = client.get(bucket_key)
    entries = json.loads(raw_entries) if raw_entries else []
    entries.append({"query": query_text, "embedding": embedding, "answer": answer})
    client.setex(bucket_key, config.CACHE_TTL_SECONDS, json.dumps(entries))
