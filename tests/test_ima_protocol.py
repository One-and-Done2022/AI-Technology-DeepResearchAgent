"""Offline run-protocol checks; no remote datasets, model calls or /tmp fixtures."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_ima_experiment as runner


def _prepare_fixture(monkeypatch, tmp_path):
    rows = []
    for index, case_id in enumerate(runner.IDS):
        count = 67 if index < 9 else 66  # 1,989 rubric items without the real dataset.
        blocked = {"title": f"Reference {case_id}", "urls": [f"https://blocked.test/{case_id}"]}
        rows.append({"idx": case_id, "prompt": f"Original question {case_id}; forbidden reference: {blocked}",
                     "language": "zh" if index < 15 else "en", "theme": f"domain {index % 5}",
                     "content": {"blocked": blocked, "rubric": {"info_recall": [f"fact {i}" for i in range(count)]}}})
    rows.append({"idx": 999, "prompt": "Not selected", "language": "zh", "theme": "other", "content": {}})
    raw = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode()
    source = tmp_path / "fixture.jsonl"
    source.write_bytes(raw)
    project = tmp_path / "project"
    technical = project / "evaluation/datasets/tech_research_mini.jsonl"
    technical.parent.mkdir(parents=True)
    technical.write_text(json.dumps({"id": "tech1", "query": "A technical question", "as_of": "2026-01-01"}) + "\n")
    real_path = Path

    def fixture_path(value):
        if str(value) == "/tmp/deepresearch_interview_sources/drb2_data.txt":
            return source
        return real_path(value)

    monkeypatch.setattr(runner, "Path", fixture_path)
    monkeypatch.setattr(runner, "ROOT", project)
    monkeypatch.setattr(runner, "DRB_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(runner.httpx, "get", lambda *a, **k: pytest.fail("Offline preparation must not fetch datasets"))
    return raw, rows


def test_prepare_freezes_original_30_cases_language_balance_and_selection(monkeypatch, tmp_path):
    raw, original = _prepare_fixture(monkeypatch, tmp_path)
    output = tmp_path / "run"
    runner.prepare(output)
    cases = json.loads((output / "datasets/drb2_cases.json").read_text())
    assert len(cases) == 30
    assert sum(case["language"] == "zh" for case in cases) == 15
    assert {int(case["id"]) for case in cases} == set(runner.IDS)
    assert (output / "datasets/drb2_original.jsonl").read_bytes() == raw
    assert cases[0]["query"] == original[0]["prompt"]
    assert cases[0]["blocked"] == original[0]["content"]["blocked"]
    selection = json.loads((output / "datasets/selection.json").read_text())
    assert selection["rubrics"] == 1989
    assert selection["compression_ids"] == runner.COMPRESSION_IDS
    assert set(selection["compression_ids"]).issubset(runner.IDS)
    tech = json.loads((output / "datasets/tech_cases.json").read_text())
    assert tech[0]["original_query"] == "A technical question"
    assert tech[0]["query"].startswith("Research only information available as of 2026-01-01.")


def test_prepare_checksum_failure_stops_before_dataset_output(monkeypatch, tmp_path):
    _prepare_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "DRB_SHA", "invalid-checksum")
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        runner.prepare(output)
    assert not (output / "datasets").exists()


def test_server_tokenizer_matches_wire_tool_arguments_without_mutating_messages(monkeypatch):
    requests = []

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["timeout"] == 30

        def post(self, url, json):
            requests.append((url, copy.deepcopy(json)))
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"tokens": [4, 5, 6], "count": 3})

    monkeypatch.setattr(runner.httpx, "Client", Client)
    tokenizer = runner.ServerTokenizer("http://localhost:8100/v1")
    messages = [{"role": "assistant", "tool_calls": [{"id": "call1", "type": "function", "function": {
        "name": "web_search", "arguments": {"query": "证据来源"},
    }}]}]
    original = copy.deepcopy(messages)
    tools = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
    assert tokenizer.apply_chat_template(messages, tokenize=True, tools=tools) == [4, 5, 6]
    assert messages == original
    url, payload = requests[0]
    assert url == "http://localhost:8100/tokenize"
    assert payload["model"] == runner.MODEL
    assert payload["tools"] == tools
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    arguments = payload["messages"][0]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(arguments, str) and json.loads(arguments) == {"query": "证据来源"}
    assert payload["add_generation_prompt"] is True
    assert tokenizer.encode("text") == [4, 5, 6]
    assert requests[1][1]["prompt"] == "text"
    assert requests[1][1]["add_special_tokens"] is False


def test_server_tokenizer_accepts_count_only_responses(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            pass

        def post(self, *args, **kwargs):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"count": 7})

    monkeypatch.setattr(runner.httpx, "Client", Client)
    assert len(runner.ServerTokenizer("http://localhost:8101/v1").encode("text")) == 7


def test_run_builds_compression_evidence_then_pairs_before_broad_comparisons(tmp_path):
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.root = tmp_path
    experiment.public = [{"id": str(runner.COMPRESSION_IDS[0])}, {"id": str(runner.COMPRESSION_IDS[1])}, {"id": "6"}]
    experiment.tech = [{"id": "tech1"}]
    experiment.eval_tasks = []
    experiment.time_left = lambda: 10000
    experiment.ledger = SimpleNamespace(snapshot=lambda: {"spent_known": 0, "reserved": 0})
    events = []

    async def one(dataset, case, method, index):
        events.append(("generate", dataset, case["id"], method))

    async def compression(case, index):
        events.append(("compression", "compression", case["id"], "pair"))

    experiment.one = one
    experiment.compression = compression
    asyncio.run(experiment.run())
    assert events[:2] == [("generate", "drb2", case["id"], "evidence_agent") for case in experiment.public[:2]]
    assert all(event[0] == "compression" for event in events[2:4])
    broad = events[4:]
    first_tech = next(i for i, event in enumerate(broad) if event[1] == "tech")
    assert first_tech == len(experiment.public) * len(runner.METHODS)
    assert all(event[1] == "drb2" for event in broad[:first_tech])
    assert {event[3] for event in broad[first_tech:]} == set(runner.METHODS)
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "budget_summary.json").exists()
