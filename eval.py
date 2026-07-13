"""M4c: CI eval gate — DeepEval Faithfulness + Contextual Precision over golden_set.json.

Runs the live CRAG pipeline for each golden item to produce actual_output and
retrieval_context, grades both with a Haiku judge (custom DeepEvalBaseLLM
wrapper around the anthropic SDK — no OpenAI key needed), prints per-item
scores, and exits 1 if either gate average is below threshold. Wired into
.github/workflows/eval.yml as the CI quality gate.
"""

import json
import sys

from deepeval.metrics import ContextualPrecisionMetric, FaithfulnessMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

import config
import crag_graph


class AnthropicJudge(DeepEvalBaseLLM):
    """Minimal DeepEvalBaseLLM wrapper so DeepEval metrics can use Haiku as judge instead of OpenAI."""

    def __init__(self, model_name: str = config.JUDGE_MODEL):
        self.model_name = model_name
        self._client = None

    def load_model(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(**config.llm_client_kwargs())
        return self._client

    def generate(self, prompt: str) -> str:
        client = self.load_model()
        response = client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def generate_with_schema(self, prompt: str, schema=None, **kwargs):
        """DeepEval's metrics ask for a pydantic-schema response. Freeform text + JSON-parsing
        (the DeepEvalBaseLLM default) is flaky across providers/models — use Anthropic's forced
        tool_use instead, same technique as crag_graph.py's _forced_tool_call, so the judge
        always returns a valid, schema-shaped object instead of hoping the model's prose parses."""
        if schema is None:
            return self.generate(prompt)
        client = self.load_model()
        tool = {
            "name": "respond",
            "description": "Provide the structured response.",
            "input_schema": schema.model_json_schema(),
        }
        response = client.messages.create(
            model=self.model_name,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
            tools=[tool],
            tool_choice={"type": "tool", "name": "respond"},
        )
        for block in response.content:
            if block.type == "tool_use":
                return schema.model_validate(block.input)
        raise RuntimeError(f"Judge did not return structured output for schema {schema.__name__}")

    async def a_generate_with_schema(self, prompt: str, schema=None, **kwargs):
        return self.generate_with_schema(prompt, schema=schema, **kwargs)

    def get_model_name(self) -> str:
        return self.model_name


def load_golden_set() -> list:
    with open(config.GOLDEN_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_test_case(item: dict) -> LLMTestCase:
    """`role` defaults to fiod_investigator (sees every classification tier, so eval measures
    pipeline quality, not RBAC) but golden_set.json items may set an explicit "role" to exercise
    a per-role slice (e.g. a confidential item as tax_advisor, or an expected-fallback item as
    helpdesk)."""
    role = item.get("role", "fiod_investigator")
    result = crag_graph.answer_query(item["input"], role, as_of=item.get("as_of"))
    retrieval_context = [c["chunk_text"] for c in result["retrieved"]]
    return LLMTestCase(
        input=item["input"],
        actual_output=result["answer"],
        expected_output=item["expected_output"],
        retrieval_context=retrieval_context,
    )


def main():
    config.require_api_key()
    judge = AnthropicJudge()
    faithfulness_metric = FaithfulnessMetric(threshold=config.FAITHFULNESS_THRESHOLD, model=judge)
    precision_metric = ContextualPrecisionMetric(threshold=config.CONTEXT_PRECISION_THRESHOLD, model=judge)

    golden_set = load_golden_set()
    faithfulness_scores, precision_scores = [], []

    for item in golden_set:
        test_case = build_test_case(item)
        print(f"[{item['input'][:60]}...]")

        if not test_case.retrieval_context:
            # RBAC/CRAG fallback item (e.g. a helpdesk query with no retrievable chunks) —
            # ContextualPrecisionMetric requires a non-empty retrieval_context, so it can't run
            # here. The only thing worth grading is whether the fixed refusal string was
            # returned verbatim (crag_graph.fallback_node never composes free text).
            score = 1.0 if test_case.actual_output == config.FALLBACK_MESSAGE else 0.0
            faithfulness_scores.append(score)
            print(f"  scored as fallback item: faithfulness={score:.2f} (context precision skipped, no retrieval_context)")
            continue

        faithfulness_metric.measure(test_case)
        precision_metric.measure(test_case)
        faithfulness_scores.append(faithfulness_metric.score)
        precision_scores.append(precision_metric.score)
        print(f"  faithfulness={faithfulness_metric.score:.2f}  context_precision={precision_metric.score:.2f}")

    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
    avg_precision = sum(precision_scores) / len(precision_scores) if precision_scores else 1.0
    print(f"\nAverage faithfulness:      {avg_faithfulness:.2f} (gate >= {config.FAITHFULNESS_THRESHOLD})")
    print(f"Average context precision: {avg_precision:.2f} (gate >= {config.CONTEXT_PRECISION_THRESHOLD})")

    if avg_faithfulness < config.FAITHFULNESS_THRESHOLD or avg_precision < config.CONTEXT_PRECISION_THRESHOLD:
        print("\nFAILED: one or more gates below threshold.")
        sys.exit(1)

    print("\nPASSED: all gates met.")


if __name__ == "__main__":
    main()
