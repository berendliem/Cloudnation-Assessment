# Skill Observation Log

Observations captured during task-oriented work. Each entry identifies a
potential skill improvement or new skill opportunity.

**Status key:** OPEN = not yet actioned | ACTIONED = skill updated/created |
DECLINED = user decided not to pursue

---

## 2026-07-13

### Observation 1: Slide decks drift from the source-of-truth architecture doc after feature work

**Status:** OPEN
**Date:** 2026-07-13
**Session context:** Auditing the assessment slide deck + speaker notes against ARCHITECTURE.md after a corpus/feature scale-up
**Skill:** slides
**Type:** open-source
**Phase/Area:** Post-generation maintenance

**Issue:** The deck and speaker notes were generated from an earlier state of the system. Subsequent feature work (temporal as_of querying, reranker swap, golden-set expansion, citation verifier) landed in code and ARCHITECTURE.md but not in the deck, leaving stale numbers (top-20 vs top-8, 6 vs 15 golden items) and missing headline features.

**Suggested improvement:** Add a rule to the slides skill: when a deck is derived from a source document (architecture doc, README), record that source in the deck (comment or footer) and re-diff the deck against it before any presentation/publish step.

**Principle:** Generated deliverables derived from a living document need an explicit re-sync check; otherwise every downstream feature change silently invalidates them.

### Observation 2: Line-number code citations in docs rot silently while the prose stays correct

**Status:** OPEN
**Date:** 2026-07-13
**Session context:** Verifying ARCHITECTURE.md against the codebase; found every `file.py:NN-MM` anchor off by 13-107 lines (one pointed into the wrong function) even though all behavioral/config claims were still accurate.
**Skill:** All skills
**Type:** open-source
**Phase/Area:** Documentation that cites code

**Issue:** A doc whose thesis was "cites the exact code" had accurate prose but stale line numbers, because source files grew after the doc was written. The `#symbol` anchors alongside the numbers stayed correct; only the fragile `:NN-MM` ranges rotted. An assessor clicking a citation would land in the wrong place, undermining the doc's credibility more than a missing citation would.

**Suggested improvement:** When authoring docs that reference code, prefer durable anchors — `file.py#symbol_name` or a quoted signature line — over raw `:NN-MM` line ranges. If line numbers are used, treat them as generated output to be re-derived (grep the symbol) on any verify pass, not hand-maintained.

**Principle:** Line numbers are the least stable thing you can cite; symbol/signature anchors convey the same "exact code" precision without rotting on the next unrelated edit.
