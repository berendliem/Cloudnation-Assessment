"""5 scripted scenarios exercising every module. Run: python demo.py

Degrades gracefully: scenarios 1 and 3 are retrieval-only (no LLM). Scenarios
2, 4 and 5 need ANTHROPIC_API_KEY or OPENROUTER_API_KEY (CRAG grading/generation)
and are skipped with a clear message if neither is set, rather than crashing.
"""

import sys
import time

import config
import retrieve
import cache

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # avoid mojibake em-dashes on Windows consoles

HAS_API_KEY = bool(config.ANTHROPIC_API_KEY or config.OPENROUTER_API_KEY)


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def scenario_1_ecli_exact_lookup():
    _banner("Scenario 1: ECLI exact-match — dense vs sparse vs RRF-fused rank")
    query = "ECLI:NL:HR:2021:1234"
    target_doc_id = "ecli_hr_2021_home_office"
    role = "helpdesk"

    dense_rank = retrieve.dense_only_rank(query, role, target_doc_id)
    sparse_rank = retrieve.sparse_only_rank(query, role, target_doc_id)
    fused_rank = retrieve.fused_rank(query, role, target_doc_id)

    print(f"Query: {query!r}  (role={role})")
    print(f"  dense-only rank : {dense_rank}")
    print(f"  sparse-only rank: {sparse_rank}")
    print(f"  RRF-fused rank  : {fused_rank}")
    print("Exact identifiers are BM25's strength (sparse should rank #1); "
          "RRF fusion should surface it near the top even if dense alone ranks it lower.")


def scenario_2_semantic_query_with_citations():
    _banner("Scenario 2: semantic query -> generated answer with inline citations")
    if not HAS_API_KEY:
        print("SKIPPED: neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set — CRAG generation needs one of them.")
        return

    import crag_graph

    query = "Aan welke voorwaarden moet een werkruimte voldoen om aftrekbaar te zijn?"
    role = "tax_advisor"
    result = crag_graph.answer_query(query, role)

    print(f"Query: {query!r}  (role={role})")
    print(f"Relevance grade: {result['relevance']}")
    print("\nAnswer:")
    print(result["answer"])


def scenario_3_rbac_block():
    _banner("Scenario 3: RBAC — same FIOD query, two roles")
    query = "Wat is de status van het FIOD onderzoek naar valse werkruimteaftrek?"
    print(f"Query: {query!r}")

    # A role may still get hits (other docs can be semantically related), but its allowed
    # classification set (config.RBAC_MAP) must NEVER include a leaked classification.
    helpdesk_hits = retrieve.search(query, role="helpdesk")
    allowed = set(config.RBAC_MAP["helpdesk"])
    classifications = [h.payload["classification"] for h in helpdesk_hits]
    leaked = [c for c in classifications if c not in allowed]
    print(f"  role=helpdesk           -> {len(helpdesk_hits)} hits, classifications={classifications}")
    if not leaked:
        print("  0 classified/fiod_secret hits (RBAC pre-filter enforced — no leak)")
    else:
        print(f"  UNEXPECTED LEAK: disallowed classifications returned: {leaked}")

    investigator_hits = retrieve.search(query, role="fiod_investigator")
    print(f"  role=fiod_investigator  -> {len(investigator_hits)} hits")
    for hit in investigator_hits:
        print(f"      {retrieve.format_citation(hit.payload)} {hit.payload['doc_id']} [{hit.payload['classification']}]")


def scenario_4_cache_hit():
    _banner("Scenario 4: semantic cache — repeat FAQ, full pipeline vs cache")
    if not HAS_API_KEY:
        print("SKIPPED: neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set — first pass needs CRAG generation to seed the cache.")
        return

    import crag_graph

    query = "Mag ik mijn thuiswerkplek aftrekken als zzp'er?"
    role = "helpdesk"

    embedding = retrieve.embed_query(query)
    cached_answer, score = cache.lookup(query, role, embedding)
    if cached_answer is None:
        start = time.perf_counter()
        result = crag_graph.answer_query(query, role)
        elapsed_full = time.perf_counter() - start
        if not result.get("citation_warnings"):
            cache.store(query, role, result["answer"], embedding)
        print(f"First call (full pipeline): {elapsed_full:.3f}s")
    else:
        print("Cache already warm from a previous run — clear Redis to see the full-pipeline path.")

    start = time.perf_counter()
    cached_answer, score = cache.lookup(query, role, embedding)
    elapsed_cache = time.perf_counter() - start
    print(f"Second call (cache lookup): {elapsed_cache:.3f}s  cosine={score:.4f} hit={cached_answer is not None}")


def scenario_5_crag_fallback_and_rewrite():
    _banner("Scenario 5: CRAG fallback (out-of-domain) and rewrite->recovery (ambiguous)")
    if not HAS_API_KEY:
        print("SKIPPED: neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set — CRAG grading needs one of them.")
        return

    import crag_graph

    out_of_domain_query = "Wat is de hoofdstad van Frankrijk?"
    role = "helpdesk"
    result = crag_graph.answer_query(out_of_domain_query, role)
    print(f"Query: {out_of_domain_query!r}")
    print(f"  relevance={result['relevance']}  fallback={result['fallback']}")
    print(f"  answer: {result['answer']}")

    ambiguous_query = "Wat zijn de regels?"
    result = crag_graph.answer_query(ambiguous_query, role)
    print(f"\nQuery: {ambiguous_query!r}")
    print(f"  relevance={result['relevance']}  rewrite_count={result['rewrite_count']}  fallback={result['fallback']}")
    print(f"  answer: {result['answer'][:300]}")


def main():
    if not HAS_API_KEY:
        print("NOTE: neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set — scenarios 2, 4 and 5 (CRAG) will be skipped.\n"
              "      Set one of them and re-run to see the full demo.")

    scenario_1_ecli_exact_lookup()
    scenario_2_semantic_query_with_citations()
    scenario_3_rbac_block()
    scenario_4_cache_hit()
    scenario_5_crag_fallback_and_rewrite()


if __name__ == "__main__":
    main()
