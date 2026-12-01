from __future__ import annotations

from evaluation.benchmarks.tech_research_bench import TechResearchBench
from scripts.run_tech_benchmark import DEFAULT_SYSTEMS, evaluate_records, render_report


def record(system="direct_llm", case_id="aiml_001", input_tokens=10, score=None, error="", judge_error=""):
    result = {
        "record_key": f"{case_id}:{system}:{input_tokens}", "case_id": case_id, "system": system,
        "report": {"content": "Transformer 使用自注意力。", "sources": [], "claims": [],
                   "runtime_metrics": {"wall_seconds": 2, "input_tokens": input_tokens,
                                       "output_tokens": 2, "tool_calls": 1}},
        "error": error, "judge_error": judge_error,
        "cost": {"amount": input_tokens / 100},
    }
    if score is not None:
        result["report_judge"] = {"content_score": score}
    return result


def test_failure_usage_is_counted_separately_from_successful_quality():
    items = [
        record(input_tokens=10, score=8),
        record(case_id="aiml_002", input_tokens=20, error="global_timeout"),
        record(case_id="aiml_003", input_tokens=30, judge_error="judge unavailable"),
    ]
    summary = evaluate_records(TechResearchBench(), items)["systems"]["direct_llm"]
    assert (summary["attempted"], summary["completed"], summary["scored"]) == (3, 2, 1)
    assert summary["input_tokens"] == 60
    assert summary["output_tokens"] == 6
    assert summary["tool_calls"] == 3
    assert summary["total_known_cost_cny"] == 0.6
    assert summary["judge_content_score"] == {"n": 1, "mean": 8.0, "median": 8.0, "stddev": 0.0, "p95": 8.0}


def test_judge_missing_never_falls_back_to_rules_for_paired_judge_score():
    summary = evaluate_records(TechResearchBench(), [record(score=8), record(system="search_agent")])
    assert "search_agent_minus_direct_llm" not in summary["paired_comparisons"]
    assert "search_agent_minus_direct_llm:rule_content_score" in summary["paired_comparisons"]
    assert summary["systems"]["search_agent"]["content_score"] == {"n": 0}


def test_null_metrics_and_unknown_usage_remain_visible():
    item = record(case_id="software_001")
    item["report"]["runtime_metrics"].pop("input_tokens")
    item["cost"] = {"amount": None}
    item["external_evidence_metrics"] = {"citation_correctness": None, "unsupported_claim_rate": None}
    summary = evaluate_records(TechResearchBench(), [item])
    metrics = summary["systems"]["direct_llm"]
    assert metrics["rule_content_score"] == {"n": 0}
    assert metrics["evidence"]["citation_correctness"] == {"n": 0}
    assert metrics["unknown_usage_runs"] == 1
    assert metrics["unknown_cost_runs"] == 1
    assert "N/A" in render_report(summary)


def test_120_repeated_records_do_not_count_as_complete_30x4():
    bench = TechResearchBench()
    repeated = evaluate_records(bench, [record() for _ in range(120)])
    assert repeated["sample_manifest"]["complete_30x4"] is False
    assert "Complete 30×4" not in render_report(repeated)
    complete = evaluate_records(bench, [record(system=system, case_id=case["id"])
                                        for case in bench.cases for system in DEFAULT_SYSTEMS])
    assert complete["sample_manifest"]["complete_30x4"] is True
    assert "Complete 30×4" in render_report(complete)


def test_existing_without_variants_receive_paired_comparisons():
    records = [record(system="full_stack", score=5)] + [
        record(system=f"full_stack_without_{module}", score=4)
        for module in ("redblue", "compressor", "memory")
    ]
    comparisons = evaluate_records(TechResearchBench(), records)["paired_comparisons"]
    for module in ("redblue", "compressor", "memory"):
        assert comparisons[f"full_stack_minus_full_stack_without_{module}"]["mean_diff"] == 1
