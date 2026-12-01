from __future__ import annotations

import asyncio
import json
import threading

from evaluation.metrics.claim_metrics import ClaimMetrics
from src.agents.summarizer import SummarizerAgent
from src.evidence.extractor import extract_claims, normalize_sources
from src.evidence.schemas import Source
from src.orchestrator.schemas import AgentResult, AgentStatus, SubTask, TaskType


def test_browser_body_replaces_search_snippet_and_keeps_identity():
    url = "https://docs.example/features"
    source = normalize_sources([
        {"role": "tool", "name": "web_search", "result": {"results": [
            {"url": url, "title": "Official feature reference", "snippet": "A repeated summary. " * 50}
        ]}},
        {"role": "tool", "name": "browser", "arguments": {"url": url},
         "result": "The feature requires version 2.0 and does not support legacy hardware."},
        {"role": "tool", "name": "browser", "arguments": {"url": url},
         "result": "[Browser Error] Network error: timeout"},
    ])[0]
    assert source.source_id == "S1"
    assert source.title == "Official feature reference"
    assert source.quote.startswith("The feature requires version 2.0")
    assert source.metadata["tool"] == "browser"
    assert source.content_hash == Source(source_id="S1", url=url, title=source.title, quote=source.quote).content_hash


def test_failed_observations_are_not_evidence():
    assert normalize_sources([
        {"role": "tool", "name": "browser", "arguments": {"url": "https://example.test"},
         "result": "[Browser Warning] No meaningful content extracted from the page."},
        {"role": "tool", "name": "web_search", "error": "timeout", "result": {"results": [
            {"url": "https://example.test", "snippet": "not available"}
        ]}},
    ]) == []


def test_table_facts_preserve_column_labels_and_cell_citations():
    sources = [Source(source_id="S1", url="https://example.test/a"), Source(source_id="S2", url="https://example.test/b")]
    claims = extract_claims(
        "| 框架 | 许可证 | 硬件支持 |\n|---|---|---|\n"
        "| Framework A | Apache-2.0 [S1] | AMD GPU [S2] |\n", sources,
    )
    assert len(claims) == 2
    assert claims[0].statement == "框架：Framework A，许可证：Apache-2.0"
    assert claims[0].citations == ["S1"]
    assert claims[1].statement == "框架：Framework A，硬件支持：AMD GPU"
    assert claims[1].citations == ["S2"]


def test_table_source_column_attaches_only_row_citations():
    sources = [Source(source_id="S1", url="https://example.test/a")]
    claims = extract_claims(
        "Project | Version | Sources\n--- | --- | ---\nProject A | 2.0 | [S1]", sources,
    )
    assert len(claims) == 1
    assert "Project：Project A，Version：2.0" in claims[0].statement
    assert claims[0].citations == ["S1"]


def _workers():
    return [AgentResult(
        task_id=name, status=AgentStatus.SUCCESS, output=f"{name} supports an independent feature [S1].",
        sources=[{"source_id": "S1", "url": f"https://{name}.example/doc", "title": name,
                  "quote": f"{name} supports an independent feature.", "quality_score": quality}],
        claims=[{"claim_id": "C1", "statement": f"{name} supports an independent feature.", "citations": ["S1"]}],
        confidence=0.8,
    ) for name, quality in [("Alpha", 0.5), ("Beta", 0.9)]]


def test_local_citation_ids_are_remapped_after_catalog_ranking():
    workers = _workers()
    sources = SummarizerAgent._collect_sources(workers)
    agent = SummarizerAgent("summarizer", policy=lambda _: {})
    prompt = agent._build_synthesis_prompt("Compare", workers, sources)
    assert "Alpha supports an independent feature [S2]." in prompt
    assert "Beta supports an independent feature [S1]." in prompt
    assert workers[0].output.endswith("[S1].")
    assert workers[0].sources[0]["source_id"] == "S1"


def test_compressed_prompt_replaces_raw_worker_outputs():
    workers = _workers()
    agent = SummarizerAgent("summarizer", policy=lambda _: {})
    prompt = agent._build_synthesis_prompt("Compare", workers, agent._collect_sources(workers), compressed_context="Selected finding [S2].")
    assert "Selected finding [S2]." in prompt
    assert "Alpha supports an independent feature [S2]." not in prompt
    assert "# Sub-task Results" not in prompt


def test_general_domain_synthesis_follows_requested_structure():
    agent = SummarizerAgent("summarizer", policy=lambda _: {})
    prompt = agent._build_synthesis_prompt("Write an English history essay", _workers(), [], general_domain=True)
    assert "Technical Comparison" not in prompt
    assert "Follow the scope, language, and structure requested" in prompt
    assert "AI technology intelligence" not in agent._system_prompt(general_domain=True)
    assert "[S1]" in agent._system_prompt(general_domain=True)
    assert "Technical Comparison" in agent._build_synthesis_prompt("Compare frameworks", _workers(), [])


def test_synthesis_runs_off_event_loop_and_saves_mapped_snapshot(tmp_path):
    released = threading.Event()

    class Policy:
        tools = ["original-tool"]

        def __call__(self, messages):
            assert self.tools is None
            assert released.wait(1), "The synthesis call blocked the asyncio event loop"
            return {"content": "Beta supports an independent feature [S1].", "usage": {"input_tokens": 123, "output_tokens": 10, "total_tokens": 133}}

    policy = Policy()
    agent = SummarizerAgent("summarizer", policy)

    async def run():
        future = asyncio.create_task(agent.run(SubTask("synthesis", TaskType.ANALYZE, "Synthesize"), {
            "query": "Compare", "results": _workers(), "snapshot_dir": str(tmp_path),
            "compressed_context": "old task-local compression", "compression_target_ratio": 0.7,
        }))
        await asyncio.sleep(0.01)
        released.set()
        return await future

    result = asyncio.run(run())
    assert result.status == AgentStatus.SUCCESS
    assert result.token_usage == 133
    assert policy.tools == ["original-tool"]
    snapshot = json.loads((tmp_path / "synthesis_input.json").read_text())
    assert "Alpha supports an independent feature [S2]." in snapshot["raw_uncompressed_context"]
    assert "old task-local compression" not in snapshot["messages"][1]["content"]
    assert "# Sub-task Results" not in snapshot["messages"][1]["content"]
    assert snapshot["sources"][0]["url"] == "https://Beta.example/doc"
    assert snapshot["evidence_verification_enabled"] is True
    assert json.loads((tmp_path / "synthesis_output.json").read_text())["usage"]["input_tokens"] == 123


def test_synthesis_restores_tools_after_model_error(tmp_path):
    class Policy:
        tools = ["original-tool"]

        def __call__(self, messages):
            raise RuntimeError("simulated model failure")

    policy = Policy()
    agent = SummarizerAgent("summarizer", policy)
    result = asyncio.run(agent.run(SubTask("synthesis", TaskType.ANALYZE, "Synthesize"), {
        "query": "Compare", "results": _workers(), "snapshot_dir": str(tmp_path),
    }))
    assert result.status == AgentStatus.FAILED
    assert policy.tools == ["original-tool"]
    assert "simulated model failure" in json.loads((tmp_path / "synthesis_output.json").read_text())["error"]


def test_missing_labels_are_unscored_instead_of_full_credit():
    metrics = ClaimMetrics.evaluate({"content": "An answer with no reference labels."})
    assert metrics["topic_coverage"] is None
    assert metrics["reference_claim_recall"] is None
    assert metrics["content_quality_score"] is None
    assert metrics["content_score"] is None


def test_empty_claim_denominator_is_unscored_but_uncited_claim_is_unsupported():
    assert all(value is None for value in ClaimMetrics.evidence_metrics([], applicable=True).values())
    metrics = ClaimMetrics.evidence_metrics([
        {"statement": "A factual assertion.", "citations": [], "verification_status": "unknown"}
    ], applicable=True)
    assert metrics["citation_entailment"] is None
    assert metrics["citation_coverage"] == 0
    assert metrics["unsupported_claim_rate"] == 1
