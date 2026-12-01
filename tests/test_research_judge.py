"""Offline protocol checks: missing data, evidence identity, and budget transport."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from evaluation.research_judge import ResearchJudge, summarize_rubrics


def _judgment(score=1, evidence=None, partial=False):
    return {"score": score, "partial": partial, "reason": "Checked the supplied evidence",
            "evidence": evidence or []}


def _transport(*values):
    calls = []
    pending = iter(values)

    async def request(system, user, max_tokens):
        calls.append({"system": system, "payload": json.loads(user), "max_tokens": max_tokens})
        value = next(pending)
        if isinstance(value, Exception):
            raise value
        return {"value": value, "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}}

    return request, calls


def test_rubrics_batch_without_losing_missing_or_partial_denominators():
    calls = []

    async def request(system, user, max_tokens):
        payload = json.loads(user)
        calls.append(payload)
        items = []
        for rubric in payload["rubric"]:
            if rubric["id"] == "info_recall:2":
                continue
            row = {**rubric, **_judgment(evidence=["A works."])}
            if rubric["id"] == "info_recall:3":
                row.update(score=0, partial=True)
            if rubric["id"] == "info_recall:4":
                row["score"] = "1"
            items.append(row)
        return {"value": {"items": items}, "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}}

    result = asyncio.run(ResearchJudge(request).judge_rubrics(
        "Question", "A works.", {"info_recall": [f"criterion {i}" for i in range(23)]},
        [{"urls": ["https://blocked.test/article"]}],
    ))
    assert [len(call["rubric"]) for call in calls] == [20, 3]
    assert calls[0]["blocked"] == [{"urls": ["https://blocked.test/article"]}]
    counts = result["summary"]["overall"]
    assert counts["eligible"] == 23
    assert counts["scored"] == 21
    assert counts["passed"] == 20
    assert counts["partial"] == 1
    assert counts["missing"] == counts["invalid"] == 1
    assert counts["rate"] == 20 / 21
    assert counts["scoring_coverage"] == 21 / 23
    assert result["usage"] == {"input_tokens": 8, "output_tokens": 6, "total_tokens": 14}


def test_rubric_summary_preserves_dimensions_and_blocked_items():
    request, _ = _transport({"items": [
        {"id": "info:1", "dimension": "info", **_judgment(1, ["Fact."])},
        {"id": "analysis:1", "dimension": "analysis", **_judgment(-1, ["Uses blocked paper."])},
    ]})
    result = asyncio.run(ResearchJudge(request).judge_rubrics(
        "Question", "Fact. Uses blocked paper.", {"info": ["fact"], "analysis": ["analysis"]},
        blocked=["blocked paper"],
    ))
    assert result["summary"]["overall"]["rate"] == 0.5
    assert result["summary"]["overall"]["blocked"] == 1
    assert result["summary"]["dimensions"]["analysis"]["rate"] == 0


def test_duplicate_ids_wrong_dimensions_and_invented_report_quotes_are_invalid():
    request, _ = _transport({"items": [
        {"id": "recall:1", "dimension": "recall", **_judgment(1, ["Fact."])},
        {"id": "recall:1", "dimension": "recall", **_judgment(0)},
        {"id": "recall:2", "dimension": "presentation", **_judgment(1, ["Fact."])},
        {"id": "recall:3", "dimension": "recall", **_judgment(1, ["Invented quote."])},
    ]})
    result = asyncio.run(ResearchJudge(request).judge_rubrics("Q", "Fact.", {"recall": ["a", "b", "c"]}))
    assert all(item["score"] is None and item["status"] == "invalid" for item in result["items"])
    assert result["summary"]["overall"]["scored"] == 0
    assert result["summary"]["overall"]["rate"] is None


def test_extract_facts_uses_no_rubric_and_retains_tables_conditions_and_uncited_facts():
    facts = [
        {"fact_id": "F1", "statement": "On A100 with batch 32, A is 20% faster.", "citations": ["S1"]},
        {"fact_id": "F2", "statement": "B was released in 2020.", "citations": []},
    ]
    request, calls = _transport("Some prose\n```json\n" + json.dumps({"facts": facts}) + "\n```")
    result = asyncio.run(ResearchJudge(request).extract_facts(
        "Compare A and B", "| A | +20% on A100, batch 32 [S1] |\nB was released in 2020.",
    ))
    assert result["facts"] == facts
    assert result["status"] == "ok"
    assert set(calls[0]["payload"]) == {"query", "report", "required_output"}
    assert "table" in calls[0]["system"] and "conditions" in calls[0]["system"]


def test_invalid_json_and_transport_failure_preserve_missing_not_failed():
    request, calls = _transport("not JSON", TimeoutError("private endpoint secret must not be echoed"))
    judge = ResearchJudge(request)
    first = asyncio.run(judge.judge_rubrics("Q", "Report", {"recall": ["a"]}))
    second = asyncio.run(judge.judge_rubrics("Q", "Report", {"recall": ["a"]}))
    assert first["usage"]["total_tokens"] == 18  # The failed parse still cost tokens.
    assert first["summary"]["overall"]["missing"] == 1
    assert second["summary"]["overall"]["failed"] == 0
    assert second["errors"] == ["Judge request failed (TimeoutError)"]
    assert len(calls) == 2  # No hidden retries.


def test_key_fact_selection_rejects_hallucinated_and_duplicate_quotes():
    source = {"source_id": "S1", "text": "A supports only CUDA. B supports ROCm."}
    request, _ = _transport({"key_facts": [
        {"fact_id": "K1", "statement": "A only supports CUDA.", "source_id": "S1", "quote": "A supports only CUDA."},
        {"fact_id": "K2", "statement": "A supports ROCm.", "source_id": "S1", "quote": "A supports ROCm."},
        {"fact_id": "K3", "statement": "CUDA support.", "source_id": "S1", "quote": "A supports only CUDA."},
        {"fact_id": "K4", "statement": "B supports ROCm.", "source_id": "S2", "quote": "B supports ROCm."},
    ]})
    result = asyncio.run(ResearchJudge(request).select_key_facts("Compare support", [source]))
    assert [fact["fact_id"] for fact in result["key_facts"]] == ["K1"]
    assert result["selected_count"] == 1
    assert result["rejected_indices"] == [1, 2, 3]
    assert result["status"] == "invalid"


def test_grounding_separates_context_support_from_actual_citation_and_missing_scores():
    sources = [{"source_id": "S1", "text": "A supports CUDA."},
               {"source_id": "S2", "text": "B supports ROCm."}]
    facts = [{"fact_id": "F1", "statement": "B supports ROCm.", "citations": ["S1"]},
             {"fact_id": "F2", "statement": "A supports CUDA.", "citations": []},
             {"fact_id": "F3", "statement": "A supports CUDA.", "citations": ["S1"]}]
    s2_quote = [{"source_id": "S2", "quote": "B supports ROCm."}]
    request, _ = _transport({"facts": [
        {"fact_id": "F1", "faithfulness": _judgment(1, s2_quote),
         "citation_support": _judgment(1, s2_quote)},  # Correct source exists but is not cited.
        {"fact_id": "F2", "faithfulness": _judgment(1, [{"source_id": "S1", "quote": "A supports CUDA."}]),
         "citation_support": _judgment(1)},  # No actual citation: local zero, not invented support.
    ]})
    result = asyncio.run(ResearchJudge(request).judge_grounding("Q", "Report", sources, facts, []))
    assert result["facts"][0]["faithfulness"]["score"] == 1
    assert result["facts"][0]["citation_support"]["status"] == "invalid"
    assert result["facts"][1]["citation_support"]["score"] == 0
    assert result["facts"][2]["faithfulness"]["status"] == "missing"
    assert result["summary"]["faithfulness"]["eligible"] == 3
    assert result["summary"]["faithfulness"]["scored"] == 2
    assert result["summary"]["citation_support"]["eligible"] == 2
    assert result["summary"]["citation_support"]["rate"] is None
    assert result["summary"]["supported_citation_coverage"]["eligible"] == 3
    assert result["summary"]["supported_citation_coverage"]["rate"] == 0


def test_partial_grounding_and_key_fact_coverage_are_binary_and_require_exact_report_evidence():
    sources = [{"source_id": "S1", "text": "On A100 with batch 32, throughput rises 20%."}]
    facts = [{"fact_id": "F1", "statement": "Throughput always rises 20%.", "citations": ["S1"]}]
    key_facts = [{"fact_id": "K1", "statement": sources[0]["text"], "source_id": "S1", "quote": sources[0]["text"]},
                 {"fact_id": "K2", "statement": "Other fact", "source_id": "S1", "quote": "A100"}]
    request, _ = _transport(
        {"facts": [{"fact_id": "F1", "faithfulness": _judgment(0, partial=True),
                    "citation_support": _judgment(0, partial=True)}]},
        {"key_facts": [{"fact_id": "K1", **_judgment(0, ["Throughput rises 20%."], partial=True)},
                       {"fact_id": "K2", **_judgment(1, ["Invented report quote"])}]},
    )
    result = asyncio.run(ResearchJudge(request).judge_grounding(
        "Q", "Throughput rises 20%.", sources, facts, key_facts,
    ))
    assert result["summary"]["faithfulness"]["rate"] == 0
    assert result["summary"]["faithfulness"]["partial"] == 1
    assert result["summary"]["key_fact_coverage"]["rate"] == 0
    assert result["summary"]["key_fact_coverage"]["scored"] == 1
    assert result["summary"]["key_fact_coverage"]["invalid"] == 1


def test_duplicate_sources_are_rejected_before_spending_budget():
    request, calls = _transport()
    with pytest.raises(ValueError, match="Duplicate source"):
        asyncio.run(ResearchJudge(request).select_key_facts("Q", [
            {"source_id": "S1", "text": "a"}, {"source_id": "S1", "text": "b"},
        ]))
    assert calls == []
    assert summarize_rubrics([])["overall"]["rate"] is None


def test_unavailable_source_text_is_unscored_rather_than_a_factual_failure():
    request, _ = _transport({"facts": [
        {"fact_id": "F1", "faithfulness": _judgment(0), "citation_support": _judgment(0)},
    ]})
    result = asyncio.run(ResearchJudge(request).judge_grounding(
        "Q", "Fact [S1]", [{"source_id": "S1", "url": "https://example.test/unavailable"}],
        [{"fact_id": "F1", "statement": "Fact", "citations": ["S1"]}], [],
    ))
    assert result["summary"]["faithfulness"]["missing"] == 1
    assert result["summary"]["citation_support"]["missing"] == 1
    assert result["summary"]["faithfulness"]["failed"] == 0


def test_successful_citation_cannot_contradict_failed_full_context_support():
    quote = [{"source_id": "S1", "quote": "A supports CUDA."}]
    request, _ = _transport({"facts": [
        {"fact_id": "F1", "faithfulness": _judgment(0), "citation_support": _judgment(1, quote)},
    ]})
    result = asyncio.run(ResearchJudge(request).judge_grounding(
        "Q", "A supports CUDA [S1]", [{"source_id": "S1", "text": "A supports CUDA."}],
        [{"fact_id": "F1", "statement": "A supports CUDA.", "citations": ["S1"]}], [],
    ))
    assert result["facts"][0]["citation_support"]["status"] == "invalid"


def test_default_transport_honours_token_cap_and_disables_sdk_retries(monkeypatch):
    import evaluation.research_judge as module

    options, requests = {}, []

    class FakeClient:
        def __init__(self, **kwargs):
            options.update(kwargs)
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"facts": []}'))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=4, total_tokens=24),
            )

    monkeypatch.setattr(module, "OpenAI", FakeClient)
    monkeypatch.setattr(module, "get_env", lambda key: {
        "DEEPSEEK_API_KEY": "test-placeholder", "DEEPSEEK_BASE_URL": "https://example.test/v1",
        "DEEPSEEK_MODEL": "test-judge",
    }[key])
    monkeypatch.setattr(module, "get_env_float", lambda key, default: default)
    result = asyncio.run(ResearchJudge().extract_facts("Q", "No facts"))
    assert options["max_retries"] == 0
    assert requests[0]["max_tokens"] == 8000
    assert requests[0]["temperature"] == 0
    assert result["usage"]["input_tokens"] == 20
    assert result["status"] == "ok"
