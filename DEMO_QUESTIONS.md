# Demo Questions

A scripted walkthrough for the Tax Authority RAG demo. Run through these in order to
exercise every module (hybrid retrieval, reranking + citations, RBAC, CRAG fallback,
semantic cache, temporal `as_of` filtering). Rows 1-6 and 8-11 exist as clickable
chips in the UI (`static/index.html`, below the composer) — clicking a chip fills the
query in the currently selected UI language and submits it immediately **under whatever
role is currently selected in the role dropdown**. The chip itself does not change the
role. To demonstrate the RBAC scenarios (rows 4/5 and the grensarbeiders pair, rows 8/9),
pick the "suggested role" from the table below in the dropdown, click the chip, then
switch the dropdown to the contrasting role and click the same chip again.
Scenario 7 (temporal `as_of`) and scenario 12 (paraphrase cache-miss) are best run via
`curl` or the composer since they need an `as_of` value or manual follow-up wording the
chips don't cover.

| # | Scenario | Question (NL) | Question (EN) | Suggested role | What it demonstrates | Expected result |
|---|----------|----------------|----------------|------|-----------------------|------------------|
| 1 | ECLI exact-match | ECLI:NL:HR:2021:1234 | ECLI:NL:HR:2021:1234 | tax_advisor | **M1** hybrid retrieval — sparse/BM25 exact-identifier match, surfaced to the top by RRF fusion | Top result is `ecli_hr_2021_home_office`; trace shows a `relevant` grade and an inline `[Uitspraak Hoge Raad, ECLI:NL:HR:2021:1234]`-style citation |
| 2 | Home-office deduction | Onder welke voorwaarden is een werkkamer thuis aftrekbaar? | Under what conditions is a home office deductible? | tax_advisor | **M2** semantic retrieval + reranking + inline citations | Answer cites Art. 3.16 (lid 1/2/3) with the 70%-criteria; citations stay in Dutch even when answer language is EN |
| 3 | Travel costs (home office) | Hoe werkt de aftrek van reiskosten bij een thuiskantoor? | How does the travel cost deduction work for a home office? | tax_advisor | **M2** semantic retrieval crossing two related articles (Art. 3.15 + Art. 3.16 cross-reference) | Answer cites Art. 3.15, lid 2/3, referencing the combined-workspace rule |
| 4 | RBAC block | Wat is de status van het FIOD-onderzoek naar werkkamerfraude? | What is the status of the FIOD investigation into home-office fraud? | helpdesk | **M4** RBAC — helpdesk's allowed classifications never include `fiod_secret` | CRAG fallback message ("Cannot answer from available documents…"); no classified content leaked, trace shows 0 fiod_secret hits |
| 5 | RBAC allowed | Wat is de status van het FIOD-onderzoek naar werkkamerfraude? | What is the status of the FIOD investigation into home-office fraud? | fiod_investigator | **M4** RBAC — same question, privileged role | Answer drawn from the `fiod_secret`-classified case file, with citations |
| 6 | Out-of-domain fallback | Wat is de hoofdstad van Frankrijk? | What is the capital of France? | helpdesk | **M3** CRAG grading → `irrelevant` → fallback (no rewrite, no hallucination) | Fallback message; trace shows `irrelevant` grade |
| 7 | Temporal `as_of` (old tarief) | Hoeveel mocht ik per kilometer aftrekken voor woon-werkverkeer vóór 2023? | How much could I deduct per kilometer for commuting before 2023? | tax_advisor | **M1/M2** `as_of` end-to-end — same query, two points in time | With `as_of` omitted (today): answer cites the current € 0,23 doc. With `as_of: "2022-06-01"`: answer switches to the € 0,19 `_oud` doc. Example: `curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" -d "{\"query\": \"Hoeveel mag ik per kilometer aftrekken voor woon-werkverkeer?\", \"role\": \"tax_advisor\", \"as_of\": \"2022-06-01\"}"` |
| 8 | Grensarbeiders (tax_advisor, allowed) | Wat is het interne fiscale standpunt over de werkruimteaftrek voor grensarbeiders? | What is the internal position on the home-office deduction for cross-border workers? | tax_advisor | **M4** RBAC — `confidential` tier reachable for `tax_advisor` | Answer drawn from `advies_memo_grensarbeiders` (confidential), with citation |
| 9 | Grensarbeiders (helpdesk, blocked) | Wat is het interne fiscale standpunt over de werkruimteaftrek voor grensarbeiders? | What is the internal position on the home-office deduction for cross-border workers? | helpdesk | **M4** RBAC — same question, contrast with #8 | CRAG fallback message; trace shows 0 `confidential` hits |
| 10 | KOR cross-wet | Tot welk omzetbedrag geldt de kleineondernemersregeling? | Up to what turnover does the small businesses scheme apply? | tax_advisor | **M2** retrieval across a second `wet` (Wet OB 1968, not Wet IB 2001) | Answer cites Art. 25 Wet OB 1968, `€ 20.000` omzetgrens |
| 11 | Zorgkosten multi-doc | Welke drempel geldt voor de aftrek van specifieke zorgkosten? | What threshold applies to the deduction of specific medical costs? | tax_advisor | **M2** reranking across the statute (Art. 6.17), the FAQ, and the HR ruling (ECLI:NL:HR:2022:9988) | Answer synthesizes the drempel rule with citations from more than one document |
| 12 | Paraphrase cache-miss | Wat is de kilometervergoeding voor woon-werkverkeer met een privéauto? | (paraphrase of #3/#7's topic in different wording) | tax_advisor | **M4** semantic cache — a paraphrase does NOT hit the 0.97-cosine cache from question 3/7 | `cache_hit: false` on first ask despite the topic overlap — the strict threshold intentionally avoids a wrong-answer false positive |

Repeat any question a second time (same role, same language) to see **M4 cache**: the
trace panel's `cache hit` badge flips to true and the answer returns near-instantly.
Note the cache is language-scoped — asking the EN and NL phrasing of the same question
are treated as separate cache entries, so they will not collide.
