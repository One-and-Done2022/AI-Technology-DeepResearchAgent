from __future__ import annotations

import asyncio
import json

import pytest

from evaluation import experiment_runtime as runtime
from src.agents.summarizer import SummarizerAgent
from src.evidence.extractor import EvidencePipeline
from src.orchestrator.schemas import AgentResult, AgentStatus, ResearchReport, SubTask, TaskType


def _workers():
    return [AgentResult(
        task_id=name, status=AgentStatus.SUCCESS, output=f"{name} supports feature X [S1].",
        sources=[{"source_id": "S1", "url": f"https://{name}.example/doc", "title": name,
                  "quote": f"{name} supports feature X.", "quality_score": quality}],
        claims=[{"claim_id": "C1", "statement": f"{name} supports feature X.", "citations": ["S1"]}],
        confidence=.8,
    ) for name, quality in [("Alpha", .5), ("Beta", .9)]]


def _snapshot(tmp_path):
    agent = SummarizerAgent('test', lambda messages: {'content': 'Alpha supports feature X [S2].', 'usage': {'total_tokens': 3}})
    agent.evidence_pipeline = EvidencePipeline(verify=False)
    asyncio.run(agent.run(SubTask('synthesis', TaskType.ANALYZE, 'synthesize'), {
        'query': 'Compare the frameworks', 'results': _workers(), 'snapshot_dir': tmp_path,
        'general_domain': False, 'compression_target_ratio': .4,
    }))
    return json.loads((tmp_path / 'synthesis_input.json').read_text())


def _install_policy(monkeypatch, *, content='A complete answer.', finish_reason='stop'):
    calls = []

    class Policy:
        def __init__(self, *args, **kwargs):
            self.collector = kwargs['usage_collector']

        def __call__(self, messages, *, tools=None):
            calls.append({'messages': messages, 'tools': tools})
            usage = {'input_tokens': 20, 'output_tokens': 5, 'total_tokens': 25, 'usage_estimated': False}
            self.collector.record({'status': 'success', 'attempts': 1, 'usage': usage})
            return {'content': content, 'usage': usage, 'finish_reason': finish_reason}

    monkeypatch.setattr(runtime, 'ExperimentPolicy', Policy)
    return calls


def test_synthesis_snapshot_mapping_is_idempotent_for_compression_replay(tmp_path):
    snapshot = _snapshot(tmp_path)
    results = [AgentResult(task_id=item['task_id'], status=AgentStatus(item['status']),
                           output=item['output'], sources=item['sources'], claims=item['claims'],
                           confidence=item['confidence']) for item in snapshot['results']]
    assert results[0].sources[0]['source_id'] == 'S2'
    assert results[0].output == 'Alpha supports feature X [S2].'
    remapped = SummarizerAgent._remap_results(results, snapshot['sources'])
    assert [result.output for result in remapped] == [result.output for result in results]
    assert [result.claims for result in remapped] == [result.claims for result in results]
    prompt = SummarizerAgent('test', None)._build_synthesis_prompt(snapshot['query'], results, snapshot['sources'])
    assert 'Alpha supports feature X [S2].' in prompt
    assert 'Beta supports feature X [S1].' in prompt
    assert '[source unavailable]' not in prompt


def test_runtime_rejects_unknown_methods_and_compression_variants(tmp_path):
    with pytest.raises(ValueError, match='Unknown research method'):
        asyncio.run(runtime.generate_research({'id': '1', 'query': 'Question'}, 'typo', 'mock', None,
                                              tmp_path, None, tmp_path))
    with pytest.raises(ValueError, match='Unknown compression variant'):
        asyncio.run(runtime.generate_compression({'id': '1', 'query': 'Question'}, {}, 'typo', 'mock', None, tmp_path))


def test_direct_generation_excludes_rubric_and_keeps_usage_when_truncated(monkeypatch, tmp_path):
    calls = _install_policy(monkeypatch, finish_reason='length')
    case = {'id': '1', 'query': 'Write a report', 'rubric': {'secret': ['Do not leak this grading fact']}}
    record = asyncio.run(runtime.generate_research(case, 'direct_llm', 'mock', None, tmp_path, None, tmp_path))
    assert record['status'] == 'failed'
    assert 'truncated' in record['error']
    assert record['report']['content'] == 'A complete answer.'
    assert record['report']['runtime_metrics']['input_tokens'] == 20
    assert 'Do not leak' not in json.dumps(calls)
    assert json.loads((tmp_path / 'usage.json').read_text())['total_tokens'] == 25


def test_research_passes_runconfig_and_domain_snapshot_flags(monkeypatch, tmp_path):
    _install_policy(monkeypatch)
    observed = []

    class Orchestrator:
        def __init__(self, **kwargs):
            self._all_results = []
            self.kwargs = kwargs

        async def run(self, query, config):
            observed.append((self, config))
            return ResearchReport(query=query, content='A report.', runtime_metrics={'synthesis_status': 'completed'})

    monkeypatch.setattr(runtime, 'Orchestrator', Orchestrator)
    for method in ('search_agent', 'evidence_agent', 'full_stack'):
        record = asyncio.run(runtime.generate_research({'id': '1', 'query': 'History'}, method, 'mock', None,
                                                      tmp_path / method, None, tmp_path))
        assert record['status'] == 'completed'
        orchestrator, config = observed[-1]
        assert config.max_concurrent == 1
        assert config.enable_context_compression == (method == 'full_stack')
        assert config.enable_iterative_research == (method == 'full_stack')
        assert orchestrator.kwargs['evidence_pipeline'].verify == (method != 'search_agent')
        assert orchestrator.general_domain is True
        assert orchestrator.snapshot_dir == tmp_path / method / 'snapshots'


def test_fallback_report_is_failed_even_if_plain_error_has_no_failure_prefix(monkeypatch, tmp_path):
    _install_policy(monkeypatch)

    class Orchestrator:
        def __init__(self, **kwargs):
            self._all_results = []

        async def run(self, query, config):
            return ResearchReport(query=query, content='connection reset by peer', runtime_metrics={'termination_reason': 'completed'})

    monkeypatch.setattr(runtime, 'Orchestrator', Orchestrator)
    record = asyncio.run(runtime.generate_research({'id': '1', 'query': 'Question'}, 'search_agent', 'mock', None,
                                                  tmp_path, None, tmp_path))
    assert record['status'] == 'failed'
    assert 'did not complete synthesis' in record['error']
    assert (tmp_path / 'worker_results.json').exists()


def test_timeout_is_recorded_as_failure_with_artifacts(monkeypatch, tmp_path):
    _install_policy(monkeypatch)

    async def timeout(awaitable, timeout):
        awaitable.close()
        raise TimeoutError('simulated wall deadline')

    monkeypatch.setattr(runtime.asyncio, 'wait_for', timeout)
    record = asyncio.run(runtime.generate_research({'id': '1', 'query': 'Question'}, 'direct_llm', 'mock', None,
                                                  tmp_path, None, tmp_path))
    assert record['status'] == 'failed'
    assert 'TimeoutError' in record['error']
    assert (tmp_path / 'report.json').exists()
    assert (tmp_path / 'usage.json').exists()


def test_compression_reuses_snapshot_settings_and_sources(monkeypatch, tmp_path):
    snapshot = _snapshot(tmp_path / 'source')
    calls = _install_policy(monkeypatch)
    case = {'id': '1', 'query': snapshot['query']}
    records = [asyncio.run(runtime.generate_compression(case, snapshot, variant, 'mock', None, tmp_path / variant))
               for variant in ('off', 'on')]
    assert all(record['status'] == 'completed' for record in records)
    assert records[0]['snapshot_hash'] == records[1]['snapshot_hash']
    assert records[0]['report']['sources'] == records[1]['report']['sources'] == snapshot['sources']
    assert all('EVIDENCE-FIRST MODE' not in call['messages'][1]['content'] for call in calls)
    assert all('Technical Comparison' in call['messages'][1]['content'] for call in calls)
    assert 'Alpha supports feature X [S2].' in calls[0]['messages'][1]['content']
    assert '# Sub-task Results' not in calls[1]['messages'][1]['content']
    assert records[0]['report']['runtime_metrics']['wall_seconds'] == records[0]['wall_seconds']
    with pytest.raises(ValueError, match='query must match'):
        asyncio.run(runtime.generate_compression({'id': '1', 'query': 'different'}, snapshot, 'off', 'mock', None, tmp_path / 'bad'))


def test_summarizer_uses_explicit_tools_override_when_policy_supports_it():
    sentinel = object()

    class Policy:
        def __call__(self, messages, *, tools=sentinel):
            assert tools is None
            return {'content': 'A report'}

    policy = Policy()
    agent = SummarizerAgent('test', policy)
    assert agent._call_without_tools([])['content'] == 'A report'
    assert not hasattr(policy, 'tools')
