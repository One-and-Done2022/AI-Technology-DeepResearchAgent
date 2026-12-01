"""Summarise one experiment directory without mixing historical result files.

Only ``root/records/**/*.json`` are read. Quality rates are averaged per task;
missing judge outputs remain missing. Compression comparisons require the same
case and source snapshot. Bootstrap resamples cases, never individual claims.
The review JSONL contains machine judgments awaiting review, not human labels.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SEED = 20261110
BOOTSTRAP_SAMPLES = 10000
GROUNDING_METRICS = (
    "faithfulness", "citation_support", "supported_citation_coverage", "key_fact_coverage",
)
RUBRIC_DIMENSIONS = ("info_recall", "analysis", "presentation")


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _count(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number >= 0 and number.is_integer() else None


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def bootstrap_by_case(values: list[tuple[str, float]]) -> dict[str, Any]:
    """Average repeated observations within a case, then bootstrap case means."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for case_id, value in values:
        grouped[case_id].append(value)
    observations = np.array([np.mean(grouped[key]) for key in sorted(grouped)], dtype=float)
    result = {
        "n_cases": len(observations), "mean": float(np.mean(observations)) if len(observations) else None,
        "ci95": None, "bootstrap_samples": BOOTSTRAP_SAMPLES, "seed": SEED,
        "interval_excludes_zero": False, "significant": False,
        "interpretation": "Exploratory paired case bootstrap; not a confirmatory significance test",
    }
    if len(observations) >= 2:
        rng = np.random.default_rng(SEED)
        means = observations[rng.integers(0, len(observations), size=(BOOTSTRAP_SAMPLES, len(observations)))].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        result["ci95"] = [float(low), float(high)]
        result["interval_excludes_zero"] = bool(low > 0 or high < 0)
        # This flag only describes the interval. Small pilot results are exploratory.
        result["significant"] = result["interval_excludes_zero"]
    return result


def _metric_counts(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if record.get("status") != "completed":
        return {}
    evaluation = record.get("evaluation") or {}
    metrics = {}
    grounding = (evaluation.get("grounding") or {}).get("summary") or {}
    extraction = evaluation.get("facts") or {}
    # A rejected extraction silently dropping claims cannot support a faithful-rate claim.
    extraction_valid = extraction.get("status", "ok") == "ok"
    for name in GROUNDING_METRICS:
        if name in grounding and (extraction_valid or name == "key_fact_coverage"):
            metrics[name] = grounding[name]
    rubrics = (evaluation.get("rubrics") or {}).get("summary") or {}
    if "overall" in rubrics:
        metrics["rubric_overall"] = rubrics["overall"]
    for name, counts in (rubrics.get("dimensions") or {}).items():
        metrics[f"rubric_{name}"] = counts
    return {name: counts for name, counts in metrics.items() if isinstance(counts, dict)}


def _merge_assessment_attempts(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [item for item in attempts if item.get("status") == "scored" and item.get("score") is not None]
    if not scored:
        return attempts[-1] if attempts else {"status": "missing", "score": None, "partial": None}
    values = {item.get("score") for item in scored}
    if len(values) > 1:
        return {"status": "invalid", "score": None, "partial": None,
                "error": "Judge score disagreement across retries",
                "retry_scores": [item.get("score") for item in scored]}
    return scored[-1]


def _merge_retry_history(root: Path) -> None:
    """Merge complementary Judge retry outputs, preserving disagreements as invalid."""
    from evaluation.research_judge import summarize_grounding, summarize_rubrics

    cases: dict[str, dict[str, Any]] = {}
    for name in ("drb2_cases.json", "tech_cases.json"):
        path = root / "datasets" / name
        if path.exists():
            cases.update({str(item["id"]): item for item in json.loads(path.read_text(encoding="utf-8"))})

    for path in (root / "records").rglob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        evaluation = record.get("evaluation")
        if not isinstance(evaluation, dict) or not evaluation.get("history"):
            continue

        def attempts_for(name: str) -> list[dict[str, Any]]:
            values = [item.get("previous") for item in evaluation["history"]
                      if item.get("name") == name and isinstance(item.get("previous"), dict)]
            if isinstance(evaluation.get(name), dict):
                values.append(evaluation[name])
            return values

        rubric_attempts = attempts_for("rubrics")
        if rubric_attempts:
            by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for attempt in rubric_attempts:
                for item in attempt.get("items", []):
                    if item.get("id"):
                        by_id[str(item["id"])].append(item)
            merged_items = []
            for candidates in by_id.values():
                merged = dict(candidates[-1])
                dimensions = {item.get("dimension") for item in candidates}
                merged.update(_merge_assessment_attempts(candidates))
                if len(dimensions) > 1:
                    merged.update(status="invalid", score=None, partial=None,
                                  error="Rubric dimension mismatch across retries")
                merged_items.append(merged)
            if merged_items:
                evaluation["rubrics"] = {
                    "items": merged_items, "summary": summarize_rubrics(merged_items),
                    "usage": {key: sum((a.get("usage") or {}).get(key, 0) or 0 for a in rubric_attempts)
                              for key in ("input_tokens", "output_tokens", "total_tokens")},
                    "errors": [error for a in rubric_attempts for error in a.get("errors", [])],
                    "retry_attempts_merged": len(rubric_attempts),
                }

        grounding_attempts = attempts_for("grounding")
        if grounding_attempts:
            facts_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
            keys_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for attempt in grounding_attempts:
                for item in attempt.get("facts", []):
                    if item.get("fact_id"):
                        facts_by_id[str(item["fact_id"])].append(item)
                for item in attempt.get("key_facts", []):
                    if item.get("fact_id"):
                        keys_by_id[str(item["fact_id"])].append(item)
            merged_facts = []
            for candidates in facts_by_id.values():
                merged = dict(candidates[-1])
                for metric in ("faithfulness", "citation_support"):
                    assessments = [item[metric] for item in candidates if isinstance(item.get(metric), dict)]
                    merged[metric] = _merge_assessment_attempts(assessments)
                merged_facts.append(merged)
            merged_keys = []
            for candidates in keys_by_id.values():
                merged = dict(candidates[-1])
                merged.update(_merge_assessment_attempts(candidates))
                merged_keys.append(merged)
            if merged_facts or merged_keys:
                evaluation["grounding"] = {
                    "facts": merged_facts, "key_facts": merged_keys,
                    "summary": summarize_grounding(merged_facts, merged_keys),
                    "usage": {key: sum((a.get("usage") or {}).get(key, 0) or 0 for a in grounding_attempts)
                              for key in ("input_tokens", "output_tokens", "total_tokens")},
                    "errors": [error for a in grounding_attempts for error in a.get("errors", [])],
                    "retry_attempts_merged": len(grounding_attempts),
                }

        case = cases.get(str(record.get("case_id")), {})
        rubric_complete = (not case.get("rubric") or
            evaluation.get("rubrics", {}).get("summary", {}).get("overall", {}).get("scoring_coverage") == 1)
        if record.get("status") != "completed":
            evaluation["complete"] = False
        elif record.get("method") == "direct_llm":
            evaluation["complete"] = bool(rubric_complete and
                (record.get("dataset") != "tech" or evaluation.get("report_quality", {}).get("value")))
        else:
            extraction = evaluation.get("facts") or {}
            facts = extraction.get("facts", [])
            required = ["faithfulness"]
            if any(item.get("citations") for item in facts):
                required.append("citation_support")
            if record.get("key_facts"):
                required.append("key_fact_coverage")
            summary = (evaluation.get("grounding") or {}).get("summary") or {}
            evaluation["complete"] = bool(rubric_complete and extraction.get("status") == "ok" and
                all(summary.get(name, {}).get("scoring_coverage") == 1 for name in required))

        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def _observed_rate(counts: dict[str, Any]) -> float | None:
    rate = _number(counts.get("rate"))
    scored, eligible = _count(counts.get("scored")), _count(counts.get("eligible"))
    if (rate is None or not 0 <= rate <= 1 or scored is None or scored == 0
            or eligible is None or scored > eligible):
        return None
    return rate


def _metric_summary(records: list[dict[str, Any]], name: str) -> dict[str, Any]:
    rows = [counts[name] for record in records if name in (counts := _metric_counts(record))]
    rates = [rate for row in rows if (rate := _observed_rate(row)) is not None]
    eligible = sum(_count(row.get("eligible")) or 0 for row in rows)
    scored = sum(_count(row.get("scored")) or 0 for row in rows)
    return {
        "macro_rate": _mean(rates), "tasks_with_metric": len(rows), "tasks_scored": len(rates),
        "tasks_missing_metric": len(records) - len(rows), "eligible": eligible, "scored": scored,
        "scoring_coverage": scored / eligible if eligible else None,
        "missing": sum(_count(row.get("missing")) or 0 for row in rows),
        "invalid": sum(_count(row.get("invalid")) or 0 for row in rows),
        "partial": sum(_count(row.get("partial")) or 0 for row in rows),
        "passed": sum(_count(row.get("passed", row.get("numerator"))) or 0 for row in rows),
        "blocked": sum(_count(row.get("blocked")) or 0 for row in rows),
    }


def _runtime(record: dict[str, Any]) -> dict[str, Any]:
    return (record.get("report") or {}).get("runtime_metrics") or {}


def _usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"scope": "all attempts; generation only; evaluator usage excluded"}
    for name in ("input_tokens", "output_tokens"):
        values = [(_count(_runtime(record).get(name)), _runtime(record).get("usage_estimated"))
                  for record in records]
        result[name] = sum(value for value, _ in values if value is not None)
        result[f"{name}_missing_attempts"] = sum(value is None for value, _ in values)
        for kind, flag in (("actual", False), ("estimated", True), ("unknown", None)):
            result[f"{kind}_{name}"] = sum(value for value, estimated in values
                                            if value is not None and estimated is flag)
    result["actual_usage_attempts"] = sum(_runtime(record).get("usage_estimated") is False for record in records)
    return result


def _group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    completed = sum(record.get("status") == "completed" for record in records)
    latencies = [value for record in records
                 if (value := _number(record.get("wall_seconds"))) is not None and value >= 0]
    metrics = set(GROUNDING_METRICS) | {"rubric_overall"} | {f"rubric_{name}" for name in RUBRIC_DIMENSIONS}
    for record in records:
        metrics.update(_metric_counts(record))
    return {
        "attempted": len(records), "completed": completed,
        "scored": sum(any(_observed_rate(row) is not None for row in _metric_counts(record).values()) for record in records),
        "failed": sum(record.get("status") == "failed" for record in records),
        "incomplete": sum(record.get("status") not in {"completed", "failed"} for record in records),
        "failure_rate": sum(record.get("status") == "failed" for record in records) / len(records) if records else None,
        "completion_rate": completed / len(records) if records else None,
        "latency_seconds": {
            "scope": "all attempts with recorded latency", "n": len(latencies),
            "median": float(np.median(latencies)) if latencies else None,
            "min": min(latencies) if latencies else None, "max": max(latencies) if latencies else None,
            "p95_exploratory": float(np.percentile(latencies, 95)) if latencies else None,
        },
        "usage": _usage(records),
        "metrics": {name: _metric_summary(records, name) for name in sorted(metrics)},
    }


def _compression_pairs(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["dataset"] == "compression" and record["method"] in {"compression_on", "compression_off"}:
            by_case[record["case_id"]][record["method"]].append(record)
    valid, invalid, quality_exclusions = [], [], []
    quality_values: dict[str, list[tuple[str, float]]] = {name: [] for name in GROUNDING_METRICS}
    for case_id in sorted(by_case):
        methods = by_case[case_id]
        on, off = methods.get("compression_on", []), methods.get("compression_off", [])
        if len(on) != 1 or len(off) != 1:
            invalid.append({"case_id": case_id, "reason": "missing_or_duplicate_method", "on": len(on), "off": len(off)})
            continue
        on, off = on[0], off[0]
        snapshot = on.get("snapshot_hash")
        if not isinstance(snapshot, str) or not snapshot or snapshot != off.get("snapshot_hash"):
            invalid.append({"case_id": case_id, "reason": "missing_or_mismatched_snapshot",
                            "on_snapshot": snapshot, "off_snapshot": off.get("snapshot_hash")})
            continue
        if any(record.get("status") != "completed" for record in (on, off)):
            invalid.append({"case_id": case_id, "reason": "incomplete_generation"})
            continue
        if any(_runtime(record).get("usage_estimated") is not False for record in (on, off)):
            invalid.append({"case_id": case_id, "reason": "input_usage_not_explicitly_actual"})
            continue
        on_tokens, off_tokens = (_count(_runtime(record).get("input_tokens")) for record in (on, off))
        if on_tokens is None or off_tokens is None or off_tokens <= 0:
            invalid.append({"case_id": case_id, "reason": "missing_or_invalid_input_tokens"})
            continue
        deltas = {}
        on_metrics, off_metrics = _metric_counts(on), _metric_counts(off)
        for name in GROUNDING_METRICS:
            pair_counts = [on_metrics.get(name, {}), off_metrics.get(name, {})]
            rates = [_observed_rate(row) for row in pair_counts]
            fully_scored = all(_count(row.get("eligible")) == _count(row.get("scored")) for row in pair_counts)
            if any(rate is None for rate in rates) or not fully_scored:
                quality_exclusions.append({"case_id": case_id, "metric": name, "reason": "missing_or_incomplete_judgment"})
                continue
            delta = rates[0] - rates[1]
            deltas[name] = delta
            quality_values[name].append((case_id, delta))
        valid.append({"case_id": case_id, "snapshot_hash": snapshot,
                      "input_tokens_on": on_tokens, "input_tokens_off": off_tokens,
                      "input_token_saving": (off_tokens - on_tokens) / off_tokens,
                      "quality_deltas_on_minus_off": deltas})
    token_delta = bootstrap_by_case([(item["case_id"], item["input_token_saving"]) for item in valid])
    off_total = sum(item["input_tokens_off"] for item in valid)
    on_total = sum(item["input_tokens_on"] for item in valid)
    return {
        "scope": "fixed-evidence synthesis only; completed generations with actual API usage",
        "planned_pair_cases_observed": len(by_case), "valid_pairs": len(valid),
        "invalid_pairs": invalid, "pairs": valid,
        "input_token_saving": {**token_delta, "macro_saving": token_delta["mean"],
            "weighted_saving": (off_total - on_total) / off_total if off_total else None,
            "input_tokens_off_total": off_total, "input_tokens_on_total": on_total},
        "quality_delta_on_minus_off": {name: bootstrap_by_case(values) for name, values in quality_values.items()},
        "quality_pair_exclusions": quality_exclusions,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return dataset/method groups and strict paired compression comparisons."""
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    invalid = []
    valid = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or any(not isinstance(record.get(key), str) or not record[key]
                                               for key in ("dataset", "method", "case_id")):
            invalid.append({"index": index, "reason": "missing_dataset_method_case_id"})
            continue
        valid.append(record)
        grouped[record["dataset"]][record["method"]].append(record)
    return {
        "protocol": "local_research_pilot_v1", "records_seen": len(records), "invalid_records": invalid,
        "limitations": [
            "DRB-II results are a local adaptation on a selected subset, not official benchmark or leaderboard scores.",
            "TechResearchBench is a project development regression set, not an independently held-out benchmark.",
            "LLM judgments are automatic estimates. audit_review.jsonl contains pending review templates, not human evaluation.",
            "Missing and invalid judgments are excluded from score denominators and their scoring coverage is reported.",
            "Compression measures the synthesis stage on identical source snapshots, not end-to-end research token savings.",
            "Latency P95 and bootstrap intervals are exploratory for small pilots; no production SLA or causal generalisation is established.",
        ],
        "datasets": {
            dataset: {method: _group_summary(items) for method, items in sorted(methods.items())}
            for dataset, methods in sorted(grouped.items())
        },
        "compression_paired": _compression_pairs(valid),
    }


def _percent(value: Any) -> str:
    number = _number(value)
    return f"{number * 100:.2f}%" if number is not None else "—"


def _decimal(value: Any) -> str:
    number = _number(value)
    return f"{number:.2f}" if number is not None else "—"


def render_report(summary: dict[str, Any]) -> str:
    """Render a concise, reviewable Chinese report with explicit sample sizes."""
    lines = [
        "# 本次研究实验结果", "",
        "仅汇总本目录 `records/**/*.json`。DRB-II 为公开子集的本地适配评估，不是官方榜单分数；",
        "tech 是项目开发回归集。质量按题宏平均，缺失判分不计零分，必须结合评分覆盖率阅读。", "",
        "| 数据集 / 方法 | 尝试 / 完成 / 已评分 | 失败率 | Faithfulness | 引用支持 | 关键事实覆盖 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, methods in summary["datasets"].items():
        for method, group in methods.items():
            metrics = group["metrics"]
            lines.append(f"| {dataset} / {method} | {group['attempted']} / {group['completed']} / {group['scored']} "
                         f"| {_percent(group['failure_rate'])} | {_percent(metrics['faithfulness']['macro_rate'])} "
                         f"| {_percent(metrics['citation_support']['macro_rate'])} | {_percent(metrics['key_fact_coverage']['macro_rate'])} |")
    lines += ["", "| 数据集 / 方法 | rubric信息 / 分析 / 呈现 | rubric已评 / 应评 | grounding已评 / 应评 | 中位 / 最小 / 最大 / P95秒 | 输入 / 输出tokens |",
              "|---|---|---:|---:|---|---:|"]
    for dataset, methods in summary["datasets"].items():
        for method, group in methods.items():
            metrics, latency, usage = group["metrics"], group["latency_seconds"], group["usage"]
            rubric_rates = " / ".join(_percent(metrics[f"rubric_{name}"]["macro_rate"]) for name in RUBRIC_DIMENSIONS)
            rubric = metrics["rubric_overall"]
            grounding = metrics["faithfulness"]
            timing = " / ".join(_decimal(latency[key]) for key in ("median", "min", "max", "p95_exploratory"))
            lines.append(f"| {dataset} / {method} | {rubric_rates} | {rubric['scored']} / {rubric['eligible']} "
                         f"| {grounding['scored']} / {grounding['eligible']} | {timing} "
                         f"| {usage['input_tokens']} / {usage['output_tokens']} |")
    paired = summary["compression_paired"]
    saving = paired["input_token_saving"]
    lines += ["", f"固定证据压缩：有效配对 **{paired['valid_pairs']}** 题；"
              f"排除 **{len(paired['invalid_pairs'])}** 对。合成阶段实际输入token题均减少 "
              f"**{_percent(saving['macro_saving'])}**，按原输入量加权减少 **{_percent(saving['weighted_saving'])}**。",
              "负值表示输入增加。只有相同case、相同snapshot、双方完成且明确记录真实usage的配对进入此比较。", "",
              "| 压缩开启 − 关闭 | 完整评分配对题数 | 平均变化（百分点） | 95%配对bootstrap区间（百分点） |",
              "|---|---:|---:|---|"]
    for name, result in paired["quality_delta_on_minus_off"].items():
        interval = result["ci95"]
        interval_text = f"[{interval[0] * 100:.2f}, {interval[1] * 100:.2f}]" if interval else "—"
        mean_text = f"{result['mean'] * 100:.2f}" if result["mean"] is not None else "—"
        lines.append(f"| {name} | {result['n_cases']} | {mean_text} | {interval_text} |")
    if paired["invalid_pairs"]:
        lines += ["", "排除记录："]
        lines += [f"- {item['case_id']}: {item['reason']}" for item in paired["invalid_pairs"]]
    lines += ["", "token总量包含全部已记录尝试，生成与外部Judge分开；估计值/未知口径/缺usage次数在summary.json列明。",
              "已评分指至少一个质量指标有有效判分，不表示全部指标完整；分维eligible/scored/missing/invalid见summary.json。",
              "P95与小样本bootstrap均为探索统计；不足2题不计算置信区间，不作显著性结论。",
              "audit_review.jsonl最多抽取30条真实机器判定，人工复核字段为空，不能称为已完成的人工评测。", ""]
    if summary.get("load_errors") or summary.get("invalid_records"):
        lines += [f"读取错误/结构无效记录：{len(summary.get('load_errors', []))} / {len(summary['invalid_records'])}，详见summary.json。", ""]
    return "\n".join(lines)


def _review_samples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for record in records:
        evaluation = record.get("evaluation") or {}
        base = {key: record.get(key) for key in ("dataset", "case_id", "method", "snapshot_hash", "record_path")}
        report = record.get("report") or {}
        for item in (evaluation.get("rubrics") or {}).get("items", []):
            if item.get("status") == "scored":
                candidates.append({**base, "kind": "rubric", "judgment": item,
                                   "report_content": report.get("content", "")})
        grounding = evaluation.get("grounding") or {}
        for fact in grounding.get("facts", []):
            for metric in ("faithfulness", "citation_support"):
                judgment = fact.get(metric) or {}
                if judgment.get("status") == "scored":
                    candidates.append({**base, "kind": metric, "fact_id": fact.get("fact_id"),
                        "statement": fact.get("statement"), "citations": fact.get("citations", []),
                        "judgment": judgment, "sources": report.get("sources", [])})
        for fact in grounding.get("key_facts", []):
            if fact.get("status") == "scored":
                candidates.append({**base, "kind": "key_fact_coverage", "judgment": fact,
                                   "report_content": report.get("content", "")})
    rng = random.Random(SEED)
    selected = rng.sample(candidates, min(30, len(candidates)))
    return [{**item, "review": {"status": "pending", "human_score": None,
                                 "reviewer": None, "reason": "", "reviewed_at": None}} for item in selected]


def generate_report(root: str | Path) -> dict[str, Any]:
    """Read this run's records, write summary.json/RESULTS.md/audit_review.jsonl."""
    root = Path(root)
    _merge_retry_history(root)
    records, load_errors = [], []
    for path in sorted((root / "records").rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("record must be an object")
            records.append({**record, "record_path": str(path.relative_to(root))})
        except (OSError, ValueError) as exc:
            load_errors.append({"path": str(path.relative_to(root)), "error_type": type(exc).__name__})
    summary = summarize_records(records)
    summary["load_errors"] = load_errors
    summary["root"] = str(root.resolve())
    samples = _review_samples(records)
    summary["audit_review"] = {"sample_count": len(samples), "seed": SEED, "status": "pending_human_review"}
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (root / "RESULTS.md").write_text(render_report(summary), encoding="utf-8")
    (root / "audit_review.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in samples), encoding="utf-8")
    return summary
