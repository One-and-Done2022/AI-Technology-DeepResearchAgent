"""Offline checks of per-question aggregation and fixed-snapshot comparisons."""
from __future__ import annotations

import json

import pytest

from evaluation.experiment_results import (bootstrap_by_case, generate_report,
    summarize_records, _merge_retry_history)


def _counts(passed, scored, eligible=None, missing=0):
    eligible = scored if eligible is None else eligible
    return {"passed": passed, "scored": scored, "eligible": eligible,
            "rate": passed / scored if scored else None, "missing": missing,
            "invalid": 0, "partial": 0, "blocked": 0}


def _record(case="a", method="compression_off", dataset="compression", tokens=100,
            snapshot="snapshot-1", status="completed", metrics=None, estimated=False):
    return {"dataset": dataset, "case_id": case, "method": method, "status": status,
            "error": None if status == "completed" else "timeout", "wall_seconds": 10.0,
            "snapshot_hash": snapshot,
            "report": {"content": "A factual report.", "sources": [], "runtime_metrics": {
                "input_tokens": tokens, "output_tokens": 20, "usage_estimated": estimated}},
            "evaluation": {"facts": {"status": "ok", "facts": []},
                           "grounding": {"summary": metrics or {}}, "rubrics": {}}}


def test_macro_metrics_do_not_pool_claims_or_convert_missing_scores_to_zero():
    records = [
        _record("a", metrics={"faithfulness": _counts(1, 1)}),
        _record("b", metrics={"faithfulness": _counts(0, 9, 10, missing=1)}),
        _record("c", metrics={"faithfulness": _counts(0, 0, 5, missing=5)}),
    ]
    group = summarize_records(records)["datasets"]["compression"]["compression_off"]
    metric = group["metrics"]["faithfulness"]
    assert metric["macro_rate"] == 0.5  # not pooled 1 / 10
    assert metric["tasks_scored"] == 2
    assert metric["eligible"] == 16
    assert metric["scored"] == 10
    assert metric["missing"] == 6
    assert metric["scoring_coverage"] == 10 / 16
    assert group["attempted"] == group["completed"] == 3
    assert group["scored"] == 2


def test_retry_merge_fills_missing_items_but_marks_conflicting_scores_invalid(tmp_path):
    (tmp_path / "datasets").mkdir()
    (tmp_path / "records" / "drb2").mkdir(parents=True)
    (tmp_path / "datasets" / "drb2_cases.json").write_text(json.dumps([
        {"id": "1", "rubric": {"info_recall": ["first", "second"]}},
    ]))
    scored = lambda score: {"score": score, "partial": False, "reason": "evidence",
                            "evidence": ["quoted report"], "status": "scored", "eligible": True}
    grounding_fact = {"fact_id": "F1", "statement": "fact", "citations": ["S1"]}
    grounding_attempt_a = {"facts": [{**grounding_fact, "faithfulness": scored(1),
                                       "citation_support": {"status": "missing", "score": None}}],
                           "key_facts": [], "summary": {}, "usage": {}, "errors": []}
    grounding_attempt_b = {"facts": [{**grounding_fact, "faithfulness": scored(1),
                                       "citation_support": scored(1)}],
                           "key_facts": [], "summary": {}, "usage": {}, "errors": []}
    record = {
        "dataset": "drb2", "case_id": "1", "method": "evidence_agent", "status": "completed",
        "report": {"content": "quoted report", "sources": []},
        "facts": [],
        "evaluation": {
            "facts": {"status": "ok", "facts": [grounding_fact]},
            "rubrics": {"items": [{"id": "r1", "dimension": "info_recall", **scored(1)}],
                        "summary": {}, "usage": {}, "errors": []},
            "grounding": grounding_attempt_b,
            "history": [
                {"name": "rubrics", "previous": {"items": [
                    {"id": "r2", "dimension": "info_recall", **scored(1)}],
                    "summary": {}, "usage": {}, "errors": []}},
                {"name": "grounding", "previous": grounding_attempt_a},
            ],
            "complete": False,
        },
    }
    path = tmp_path / "records" / "drb2" / "1__evidence_agent.json"
    path.write_text(json.dumps(record))

    _merge_retry_history(tmp_path)
    merged = json.loads(path.read_text())
    assert merged["evaluation"]["rubrics"]["summary"]["overall"]["scoring_coverage"] == 1
    grounding = merged["evaluation"]["grounding"]["summary"]
    assert grounding["faithfulness"]["scoring_coverage"] == 1
    assert grounding["citation_support"]["scoring_coverage"] == 1
    assert merged["evaluation"]["complete"] is True


def test_failed_attempt_usage_and_latency_remain_visible_but_scores_are_excluded():
    success = _record("a", tokens=100, metrics={"faithfulness": _counts(1, 1)})
    failed = _record("b", tokens=200, status="failed", metrics={"faithfulness": _counts(1, 1)}, estimated=True)
    failed["wall_seconds"] = 40
    group = summarize_records([success, failed])["datasets"]["compression"]["compression_off"]
    assert group["attempted"] == 2 and group["completed"] == group["scored"] == 1
    assert group["failure_rate"] == 0.5
    assert group["usage"]["input_tokens"] == 300
    assert group["usage"]["actual_input_tokens"] == 100
    assert group["usage"]["estimated_input_tokens"] == 200
    assert group["latency_seconds"]["median"] == 25
    assert group["latency_seconds"]["min"] == 10
    assert group["latency_seconds"]["max"] == 40
    assert group["latency_seconds"]["p95_exploratory"] == pytest.approx(38.5)


def test_snapshot_mismatch_estimated_usage_and_incomplete_pairs_are_rejected():
    records = [
        _record("mismatch"), _record("mismatch", "compression_on", snapshot="other"),
        _record("estimated"), _record("estimated", "compression_on", estimated=True),
        _record("failure"), _record("failure", "compression_on", status="failed"),
        _record("missing"),
        _record("unknown"), _record("unknown", "compression_on", estimated=None),
    ]
    paired = summarize_records(records)["compression_paired"]
    assert paired["valid_pairs"] == 0
    assert len(paired["invalid_pairs"]) == 5
    assert paired["input_token_saving"]["macro_saving"] is None
    assert paired["input_token_saving"]["significant"] is False
    assert {item["reason"] for item in paired["invalid_pairs"]} == {
        "missing_or_mismatched_snapshot", "input_usage_not_explicitly_actual",
        "incomplete_generation", "missing_or_duplicate_method",
    }


def test_real_input_savings_report_both_macro_and_weighted_values():
    records = [
        _record("a", tokens=100), _record("a", "compression_on", tokens=50),
        _record("b", tokens=300), _record("b", "compression_on", tokens=270),
    ]
    paired = summarize_records(records)["compression_paired"]
    assert paired["valid_pairs"] == 2
    savings = paired["input_token_saving"]
    assert savings["macro_saving"] == pytest.approx(0.3)
    assert savings["weighted_saving"] == pytest.approx(0.2)
    assert savings["input_tokens_off_total"] == 400
    assert savings["input_tokens_on_total"] == 320
    assert savings["n_cases"] == 2
    assert savings["ci95"] is not None


def test_quality_delta_uses_complete_paired_judgments_and_original_case_identity():
    records = [
        _record("a", metrics={"faithfulness": _counts(1, 2)}),
        _record("a", "compression_on", metrics={"faithfulness": _counts(2, 2)}),
        _record("b", metrics={"faithfulness": _counts(1, 2)}),
        _record("b", "compression_on", metrics={"faithfulness": _counts(1, 1, 2, missing=1)}),
    ]
    paired = summarize_records(records)["compression_paired"]
    delta = paired["quality_delta_on_minus_off"]["faithfulness"]
    assert delta["n_cases"] == 1
    assert delta["mean"] == 0.5
    assert delta["ci95"] is None
    assert delta["significant"] is False
    assert {"case_id": "b", "metric": "faithfulness", "reason": "missing_or_incomplete_judgment"} in paired["quality_pair_exclusions"]


def test_bootstrap_is_deterministic_and_repeated_claims_do_not_expand_sample_size():
    samples = [("a", 0.0), ("a", 1.0), ("b", -0.5)]
    first, second = bootstrap_by_case(samples), bootstrap_by_case(samples)
    assert first == second
    assert first["n_cases"] == 2
    assert first["mean"] == 0
    assert first["bootstrap_samples"] == 10000
    assert first["seed"] == 20261110
    assert first["interval_excludes_zero"] is False


def test_rubric_dimensions_and_bad_extractions_stay_separate():
    record = _record("a", "full_stack", "drb2", metrics={"faithfulness": _counts(1, 1),
                                                           "key_fact_coverage": _counts(1, 2)})
    record["evaluation"]["facts"]["status"] = "invalid"
    record["evaluation"]["rubrics"] = {"summary": {
        "overall": _counts(2, 3, 4, missing=1),
        "dimensions": {"info_recall": _counts(1, 1), "analysis": _counts(0, 1),
                       "presentation": _counts(1, 1, 2, missing=1)},
    }}
    group = summarize_records([record])["datasets"]["drb2"]["full_stack"]
    assert group["metrics"]["rubric_info_recall"]["macro_rate"] == 1
    assert group["metrics"]["rubric_analysis"]["macro_rate"] == 0
    assert group["metrics"]["rubric_presentation"]["scoring_coverage"] == 0.5
    assert group["metrics"]["faithfulness"]["macro_rate"] is None
    assert group["metrics"]["key_fact_coverage"]["macro_rate"] == 0.5


def test_generate_report_reads_only_own_records_and_samples_machine_judgments(tmp_path):
    folder = tmp_path / "records" / "drb2"
    folder.mkdir(parents=True)
    record = _record("a", "direct_llm", "drb2")
    record["evaluation"]["rubrics"] = {"items": [
        {"id": f"info:{i}", "dimension": "info_recall", "text": f"Criterion {i}",
         "score": 1, "partial": False, "reason": "Machine judge reason", "evidence": ["A factual report."],
         "status": "scored", "eligible": True}
        for i in range(45)
    ], "summary": {"overall": _counts(45, 45), "dimensions": {"info_recall": _counts(45, 45)}}}
    (folder / "a__direct_llm.json").write_text(json.dumps(record))
    (folder / "broken.json").write_text("{not-json")
    (tmp_path / "legacy.json").write_text(json.dumps(_record("legacy")))
    old = tmp_path / "old_results"
    old.mkdir()
    (old / "summary.json").write_text(json.dumps(_record("old")))
    summary = generate_report(tmp_path)
    assert summary["records_seen"] == 1
    assert len(summary["load_errors"]) == 1
    assert set(summary["datasets"]) == {"drb2"}
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    text = (tmp_path / "RESULTS.md").read_text()
    assert "不是官方榜单" in text
    assert "不能称为已完成的人工评测" in text
    audit = [json.loads(line) for line in (tmp_path / "audit_review.jsonl").read_text().splitlines()]
    assert len(audit) == 30
    assert all(item["review"]["status"] == "pending" and item["review"]["human_score"] is None for item in audit)
    previous = (tmp_path / "audit_review.jsonl").read_text()
    generate_report(tmp_path)
    assert (tmp_path / "audit_review.jsonl").read_text() == previous


def test_unknown_usage_is_not_treated_as_actual_and_missing_counts_are_visible():
    record = _record(estimated=None)
    del record["report"]["runtime_metrics"]["output_tokens"]
    group = summarize_records([record])["datasets"]["compression"]["compression_off"]
    assert group["usage"]["unknown_input_tokens"] == 100
    assert group["usage"]["actual_input_tokens"] == 0
    assert group["usage"]["output_tokens_missing_attempts"] == 1
