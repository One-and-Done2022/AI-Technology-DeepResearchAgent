"""Pinned, per-run local model assembly and auditable external judge transport."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import uuid
import threading
from typing import Any

from openai import OpenAI

from src.adversarial import RedBlueAuditor
from src.agents.summarizer import SummarizerAgent
from src.compressor import EvidencePreservingCompressor
from src.evidence.extractor import EvidencePipeline
from src.memory import EvidenceMemory
from src.models.experiment_policy import ExperimentPolicy, ExperimentUsageCollector
from src.orchestrator.agent_pool import AgentPool
from src.orchestrator.orchestrator import Orchestrator
from src.orchestrator.schemas import AgentResult, AgentStatus, ResearchReport, RunConfig, SubTask, TaskType
from src.planner.planner import Planner
from src.tools.experiment_tools import build_experiment_tools
from src.utils.env_config import get_env

MODEL = 'cyankiwi/Qwen3.8-27B-AWQ-INT4'
MODEL_REVISION = 'e3a700906e6a73ba4290b1873dc2ba8198527ab5'
METHODS = {'direct_llm', 'search_agent', 'evidence_agent', 'full_stack'}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               default=lambda x: getattr(x, 'value', str(x))), encoding='utf-8')
    temp.replace(path)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class DomainPlanner(Planner):
    def _build_prompt(self, query: str, memory: str, max_tasks: int | None = None) -> str:
        return ('Create a compact research DAG for the ORIGINAL user request below. '
                'Follow its language, domain, dates and source restrictions. Do not introduce AI/software '
                'topics unless requested. Prefer directly relevant primary evidence. '
                f'Output at most {max_tasks or 4} tasks. dependencies must form a DAG and reference existing task_id values. '
                'Use SEARCH to collect sources, ANALYZE to compare findings, VERIFY for numerical/controversial claims. '
                'Return JSON only with this schema: '
                '{"sub_tasks":[{"task_id":"t1","task_type":"search","description":"specific research goal",'
                '"dependencies":[],"context_keys":[],"timeout_seconds":null,"priority":1,'
                '"expected_type":"factual","search_hints":["specific query"],'
                '"source_requirements":[],"verification_required":false}]}\n\n'
                'Original request:\n' + query + '\n\nPrevious findings:\n' + memory)


class BudgetJudgeTransport:
    """Reserve a UTF-8-byte token upper bound before every paid attempt."""
    def __init__(self, ledger: Any, directory: Path, concurrency: int = 4) -> None:
        self.ledger, self.directory = ledger, directory
        self.semaphore = asyncio.Semaphore(concurrency)
        self.model = get_env('DEEPSEEK_MODEL')
        self.client = OpenAI(base_url=get_env('DEEPSEEK_BASE_URL'), api_key=get_env('DEEPSEEK_API_KEY'),
                             timeout=120, max_retries=0)
        self.disabled_error: str | None = None
        self._disabled_lock = threading.Lock()
        directory.mkdir(parents=True, exist_ok=True)

    async def __call__(self, system: str, user: str, max_tokens: int) -> dict[str, Any]:
        with self._disabled_lock:
            if self.disabled_error:
                raise RuntimeError(f'Judge circuit open after provider rejection: {self.disabled_error}')
        request = {'model': self.model, 'temperature': 0, 'max_tokens': max_tokens,
                   'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
        upper_input = len((system + user).encode('utf-8')) + 2048
        async with self.semaphore:
            for attempt in range(2):
                self.ledger.check_deadline()
                remaining = self.ledger.deadline - time.time() if self.ledger.deadline else 120
                if remaining < 5:
                    raise RuntimeError('Insufficient remaining time for a judge request')
                call_id = uuid.uuid4().hex
                amount = self.ledger.estimate_judge(upper_input, max_tokens)
                self.ledger.reserve(call_id, amount, 'judge')
                started = time.monotonic()
                artifact = {'id': call_id, 'attempt': attempt, 'request': request, 'reserved_cny': amount}
                artifact['status'] = 'pending'
                write_json(self.directory / f'{call_id}.json', artifact)
                def paid_request():
                    # Keep settlement and artifacts inside the worker: cancelling
                    # an asyncio waiter does not cancel an in-flight HTTP call.
                    try:
                        response = self.client.chat.completions.create(**request, timeout=min(120, remaining))
                        raw = response.model_dump(mode='json')
                        usage = {'input_tokens': response.usage.prompt_tokens,
                                 'output_tokens': response.usage.completion_tokens,
                                 'total_tokens': response.usage.total_tokens} if response.usage else {}
                        artifact.update(status='success', response=raw, usage=usage,
                                        elapsed_seconds=time.monotonic() - started)
                        estimate = self.ledger.estimate_judge(usage['input_tokens'], usage['output_tokens']) if usage else amount
                        self.ledger.settle(call_id, None, {'conservative_cost_cny': estimate,
                                                         'usage': usage, 'status': 'success'})
                        return {'value': response.choices[0].message.content or '', 'usage': usage}
                    except Exception as error:
                        status = getattr(error, 'status_code', None)
                        if status == 402:
                            with self._disabled_lock:
                                self.disabled_error = 'HTTP 402 payment or account balance rejection'
                        artifact.update(status='failed', error_type=type(error).__name__, error=str(error),
                                        elapsed_seconds=time.monotonic() - started)
                        self.ledger.settle(call_id, None, {'status': 'failed', 'error_type': type(error).__name__})
                        raise
                    finally:
                        write_json(self.directory / f'{call_id}.json', artifact)
                try:
                    return await asyncio.to_thread(paid_request)
                except Exception as error:
                    status = getattr(error, 'status_code', None)
                    if attempt == 0 and status in {429, 500, 502, 503, 504}:
                        await asyncio.sleep(2)
                        continue
                    raise
        raise AssertionError('unreachable')


async def generate_research(case: dict, method: str, endpoint: str, tokenizer: Any,
                            directory: Path, ledger: Any, cache_dir: Path,
                            no_task_timeout: bool = False) -> dict:
    if method not in METHODS:
        raise ValueError(f'Unknown research method: {method}')
    directory.mkdir(parents=True, exist_ok=True)
    collector = ExperimentUsageCollector()
    def policy(role: str, max_tokens: int) -> ExperimentPolicy:
        return ExperimentPolicy(MODEL, endpoint, tokenizer=tokenizer, max_tokens=max_tokens,
                                timeout=None if no_task_timeout else 120,
                                artifact_dir=directory / 'model_calls' / role,
                                usage_collector=collector)
    started = time.monotonic()
    error = None
    report: dict = {}
    orchestrator = None
    try:
        if method == 'direct_llm':
            request = asyncio.to_thread(policy('direct', 6144), [
                {'role': 'system', 'content': 'Answer the original research request in its language and requested structure. Distinguish known facts, analysis and uncertainty. Do not invent URLs or claim to have browsed.'},
                {'role': 'user', 'content': case['query']},
            ])
            response = await request if no_task_timeout else await asyncio.wait_for(request, timeout=420)
            report = asdict(ResearchReport(query=case['query'], content=response['content'], verification_applicability=False))
            report['runtime_metrics']['finish_reason'] = response.get('finish_reason')
            if response.get('finish_reason') == 'length':
                raise RuntimeError('Direct answer was truncated by the output token limit')
        else:
            verify = method in {'evidence_agent', 'full_stack'}
            tools_factory = lambda: build_experiment_tools(
                ledger=ledger, blocked=case.get('blocked', {}), cache_dir=cache_dir,
                access_log=directory / 'tool_access.jsonl', asof=case.get('as_of', ''),
                run_id=directory.name, search_backend='bocha')
            pool = AgentPool(policy_factory=lambda: policy('worker', 2048), tools_factory=tools_factory,
                             agent_kwargs={'max_tool_calls': 4, 'verify_evidence': verify})
            orchestrator = Orchestrator(planner=DomainPlanner(policy('planner', 3072)), agent_pool=pool,
                                        summarizer_policy=policy('synthesis', 6144),
                                        evidence_pipeline=EvidencePipeline(verify=verify),
                                        red_blue_auditor=RedBlueAuditor(max_rounds=2, expose_audit=False),
                                        context_compressor=EvidencePreservingCompressor(), shared_memory=EvidenceMemory())
            orchestrator.snapshot_dir = directory / 'snapshots'
            orchestrator.general_domain = True
            config = RunConfig(max_concurrent=1,
                               global_timeout_seconds=None if no_task_timeout else 420,
                               max_replan_rounds=1,
                               max_plan_tasks=4, enable_iterative_research=method == 'full_stack',
                               max_research_rounds=2, min_sources_per_task=1, max_followup_tasks=2,
                               enable_adversarial_audit=method == 'full_stack',
                               enable_context_compression=method == 'full_stack',
                               enable_shared_memory=method == 'full_stack', compression_target_ratio=.65)
            run = orchestrator.run(case['query'], config)
            report = asdict(await run if no_task_timeout else await asyncio.wait_for(run, timeout=420))
            metrics = report.get('runtime_metrics', {})
            if (metrics.get('partial') or metrics.get('synthesis_status') != 'completed'
                    or report['content'].startswith(('Research failed', 'Synthesis failed', 'Synthesis error', 'Synthesis timed out'))):
                raise RuntimeError('Research did not complete synthesis: ' + metrics.get('termination_reason', 'failed'))
        if not report.get('content', '').strip():
            raise RuntimeError('Empty final answer')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        if not report:
            report = asdict(ResearchReport(query=case['query'], content=''))
    finally:
        if orchestrator is not None:
            write_json(directory / 'worker_results.json', [asdict(x) for x in orchestrator._all_results])
        usage = collector.snapshot()
        report.setdefault('runtime_metrics', {}).update({k: v for k, v in usage.items() if k != 'records'})
        report['runtime_metrics']['wall_seconds'] = round(time.monotonic() - started, 3)
        report['runtime_metrics']['endpoint'] = endpoint
        write_json(directory / 'usage.json', usage)
        write_json(directory / 'report.json', report)
        (directory / 'report.md').write_text(report.get('content', ''), encoding='utf-8')
    return {'case_id': case['id'], 'method': method, 'model': MODEL, 'model_revision': MODEL_REVISION,
            'endpoint': endpoint, 'status': 'failed' if error else 'completed', 'error': error,
            'wall_seconds': report['runtime_metrics']['wall_seconds'], 'report': report}


async def generate_compression(case: dict, snapshot: dict, variant: str, endpoint: str,
                               tokenizer: Any, directory: Path,
                               no_task_timeout: bool = False) -> dict:
    """A/B use the same actual worker snapshot; no retrieval/audit/memory here."""
    if variant not in {'off', 'on'}:
        raise ValueError(f'Unknown compression variant: {variant}')
    if case['query'] != snapshot['query']:
        raise ValueError('Compression query must match the frozen snapshot')
    directory.mkdir(parents=True, exist_ok=True)
    results = [AgentResult(task_id=x['task_id'], status=AgentStatus(x['status']), output=x['output'],
                           sources=x['sources'], claims=x['claims'], confidence=x['confidence'])
               for x in snapshot['results']]
    sources = snapshot['sources']
    raw = snapshot['raw_uncompressed_context']
    ratio = float(snapshot.get('compression_target_ratio', .65))
    compressor = EvidencePreservingCompressor().compress(raw, claims=[x for r in results for x in r.claims],
                                                          max_chars=max(1, int(len(raw) * ratio)))
    agent = SummarizerAgent(name='compression_ablation', policy=None)
    agent.evidence_pipeline = EvidencePipeline(verify=bool(snapshot.get('evidence_verification_enabled', True)))
    general_domain = bool(snapshot.get('general_domain', True))
    messages = [{'role': 'system', 'content': agent._system_prompt(general_domain=general_domain)},
                {'role': 'user', 'content': agent._build_synthesis_prompt(
                    case['query'], results, sources, compressed_context=compressor.text if variant == 'on' else '',
                    general_domain=general_domain)}]
    write_json(directory / 'input.json', {'query': case['query'], 'sources': sources, 'messages': messages,
                                         'snapshot_hash': stable_hash(snapshot), 'variant': variant,
                                         'compression': compressor.metrics()})
    collector = ExperimentUsageCollector()
    policy = ExperimentPolicy(MODEL, endpoint, tokenizer=tokenizer,
                              timeout=None if no_task_timeout else 120, max_tokens=6144,
                              artifact_dir=directory / 'model_calls', usage_collector=collector)
    started = time.monotonic()
    error, content = None, ''
    try:
        request = asyncio.to_thread(policy, messages, tools=None)
        response = await request if no_task_timeout else await asyncio.wait_for(request, timeout=180)
        content = response['content']
        if not content.strip():
            raise RuntimeError('Empty synthesis')
        if response.get('finish_reason') == 'length':
            raise RuntimeError('Synthesis was truncated by the output token limit')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    usage = collector.snapshot()
    report = {'query': case['query'], 'content': content, 'sources': sources,
              'runtime_metrics': {k: v for k, v in usage.items() if k != 'records'}}
    report['runtime_metrics']['wall_seconds'] = round(time.monotonic() - started, 3)
    write_json(directory / 'usage.json', usage)
    write_json(directory / 'report.json', report)
    (directory / 'report.md').write_text(content, encoding='utf-8')
    return {'case_id': case['id'], 'method': 'compression_' + variant, 'model': MODEL,
            'model_revision': MODEL_REVISION, 'endpoint': endpoint, 'status': 'failed' if error else 'completed',
            'error': error, 'snapshot_hash': stable_hash(snapshot), 'wall_seconds': report['runtime_metrics']['wall_seconds'],
            'report': report}
