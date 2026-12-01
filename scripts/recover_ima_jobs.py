"""Durable, independent tech generation and compression assessment recovery."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
from openai import AsyncOpenAI

from evaluation.experiment_budget import BudgetLedger
from evaluation.experiment_runtime import (MODEL_REVISION, generate_research, stable_hash, write_json)
from evaluation.research_judge import ResearchJudge, _normalise_rubric, summarize_grounding, summarize_rubrics
from scripts.run_ima_experiment import ServerTokenizer, code_hash
from src.utils.env_config import get_env


def now():
    return datetime.now(timezone.utc).isoformat()


def link_copy(src, dst):
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def prepare(source: Path, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        return
    old = json.loads((source / 'manifest.json').read_text())
    for name in ('datasets', 'compression_inputs'):
        shutil.copytree(source / name, root / name, copy_function=link_copy)
    for dataset in ('tech', 'compression'):
        for path in (source / 'records' / dataset).glob('*.json'):
            record = json.loads(path.read_text())
            if record.get('status') != 'completed':
                continue
            write_json(root / 'records' / dataset / path.name, record)
            variant = record['method'].removeprefix('compression_') if dataset == 'compression' else record['method']
            rel = Path('generation') / dataset / str(record['case_id']) / variant
            if (source / rel).exists():
                shutil.copytree(source / rel, root / rel, copy_function=link_copy)
    snapshot_files = []
    for folder in ('src', 'evaluation', 'scripts', 'configs'):
        for path in (ROOT / folder).rglob('*'):
            if path.is_file() and path.suffix in {'.py', '.yaml', '.jsonl'}:
                snapshot_files.append(path)
    for path in snapshot_files:
        dest = root / 'code_snapshot' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    write_json(root / 'manifest.json', {
        **old, 'run_id': root.name, 'source_run_id': old['run_id'], 'source_root': str(source),
        'started_at': now(), 'code_hash': code_hash(), 'deadline': None,
        'budget_cny_this_run': None, 'external_budget_cny_total': None,
        'endpoints': ['http://127.0.0.1:8101/v1'], 'no_task_timeout': True,
        'judge_recovery_protocol': 'preserve_valid_assessments_repair_missing_small_batches_v1',
        'judge_thinking': False, 'judge_json_object': True,
        'note': 'GPU 0 occupied by another workload; GPU 1 generation and external Judge run independently.',
    })


def ledger(root):
    return BudgetLedger(root / 'budget.jsonl', limit_cny=None, deadline=None,
                        judge_input_per_m=3, judge_output_per_m=9, search_per_call=.036)


def status(root, mode, **values):
    write_json(root / f'{mode}_status.json', {'updated_at': now(), 'pid': os.getpid(), **values})


async def generate(root: Path, endpoint: str):
    client = httpx.AsyncClient(timeout=5)
    while True:
        try:
            response = await client.get(endpoint + '/models')
            response.raise_for_status()
            break
        except httpx.HTTPError:
            status(root, 'generation', state='waiting_for_model', endpoint=endpoint)
            await asyncio.sleep(10)
    await client.aclose()
    budget = ledger(root)
    tokenizer = ServerTokenizer(endpoint)
    manifest = json.loads((root / 'manifest.json').read_text())
    cases = json.loads((root / 'datasets/tech_cases.json').read_text())
    methods = ('direct_llm', 'search_agent', 'evidence_agent', 'full_stack')
    slots = asyncio.Semaphore(2)
    completed = 0

    async def one(case, method):
        nonlocal completed
        path = root / 'records/tech' / f'{case["id"]}__{method}.json'
        if path.exists() and json.loads(path.read_text()).get('status') == 'completed':
            completed += 1
            return
        async with slots:
            directory = root / 'generation/tech' / str(case['id']) / method
            # Distinct attempts preserve partial requests from an interrupted generation.
            for attempt in range(1, 3):
                attempt_dir = directory / 'attempts' / uuid.uuid4().hex
                print('START', case['id'], method, 'attempt', attempt, flush=True)
                record = await generate_research(case, method, endpoint, tokenizer, attempt_dir,
                    budget, root / 'tool_cache', no_task_timeout=True)
                record.update(dataset='tech', dataset_revision=case.get('dataset_revision'),
                    source_case_hash=stable_hash(case), code_hash=manifest['code_hash'],
                    model_revision=MODEL_REVISION, run_id=root.name, repeat_id=0,
                    generation_artifact_dir=str(attempt_dir.relative_to(root)), generation_attempt=attempt)
                write_json(attempt_dir / 'record.json', record)
                write_json(path, record)
                print('DONE', case['id'], method, record['status'], record['wall_seconds'], flush=True)
                if record['status'] == 'completed':
                    completed += 1
                    break
            status(root, 'generation', state='running', completed=completed, planned=120)

    await asyncio.gather(*(one(case, method) for case in cases for method in methods))
    counts = Counter(json.loads(p.read_text()).get('status') for p in (root/'records/tech').glob('*.json'))
    status(root, 'generation', state='complete' if counts.get('completed') == 120 else 'incomplete',
           counts=dict(counts), planned=120)


class JudgeTransport:
    def __init__(self, root):
        self.root = root
        self.ledger = ledger(root)
        self.client = AsyncOpenAI(base_url=get_env('DEEPSEEK_BASE_URL'),
            api_key=get_env('DEEPSEEK_API_KEY'), timeout=240, max_retries=0)
        self.slots = asyncio.Semaphore(4)
        self.blocked = None

    async def __call__(self, system, user, max_tokens):
        request = {'model': get_env('DEEPSEEK_MODEL'), 'temperature': 0,
            'max_tokens': max_tokens, 'response_format': {'type': 'json_object'},
            'extra_body': {'enable_thinking': False},
            'messages': [{'role': 'system', 'content': system + getattr(self, 'evidence_format_instructions',
                ' All evidence fields MUST be JSON arrays, even for one quote. Use short EXACT '
                'contiguous substrings copied from the permitted text. Do not translate quotes. '
                'Scores must be integers, partial must be boolean. Return ALL supplied IDs.')},
                         {'role': 'user', 'content': user}]}
        async with self.slots:
            for attempt in range(3):
                if self.blocked:
                    raise RuntimeError(self.blocked)
                call_id = uuid.uuid4().hex
                amount = self.ledger.estimate_judge(len((system + user).encode()) + 4096, max_tokens)
                self.ledger.reserve(call_id, amount, 'judge')
                path = self.root / 'judge_calls' / f'{call_id}.json'
                artifact = {'id': call_id, 'started_at': now(), 'status': 'pending',
                            'attempt': attempt, 'request': request}
                write_json(path, artifact)
                started = time.monotonic()
                try:
                    resp = await self.client.chat.completions.create(**request)
                    usage = {'input_tokens': resp.usage.prompt_tokens,
                             'output_tokens': resp.usage.completion_tokens,
                             'total_tokens': resp.usage.total_tokens} if resp.usage else {}
                    artifact.update(status='success', response=resp.model_dump(mode='json'), usage=usage)
                    self.ledger.settle(call_id, None, {'conservative_cost_cny':
                        self.ledger.estimate_judge(usage['input_tokens'], usage['output_tokens']) if usage else amount,
                        'usage': usage, 'status': 'success'})
                    return {'value': resp.choices[0].message.content or '', 'usage': usage}
                except Exception as exc:
                    code = getattr(exc, 'status_code', None)
                    artifact.update(status='failed', error_type=type(exc).__name__, status_code=code)
                    self.ledger.settle(call_id, None, {'status': 'failed', 'error_type': type(exc).__name__})
                    if code in (401, 402, 403):
                        self.blocked = f'Judge provider rejected HTTP {code}'
                    if self.blocked or attempt == 2 or code not in (None, 429, 500, 502, 503, 504):
                        raise
                    await asyncio.sleep(2 ** attempt)
                finally:
                    artifact['elapsed_seconds'] = time.monotonic() - started
                    write_json(path, artifact)


def recovered_rubrics(evaluation):
    """Keep the earliest valid assessment per rubric; never select by score."""
    attempts = [x['previous'] for x in evaluation.get('history', [])
                if x.get('name') == 'rubrics' and isinstance(x.get('previous'), dict)]
    attempts.append(evaluation.get('rubrics') or {})
    items = {}
    for attempt in attempts:
        for row in attempt.get('items', []):
            key = row.get('id')
            if key not in items or items[key].get('status') != 'scored':
                items[key] = row
    return items


def recovered_grounding(evaluation, facts, key_facts):
    attempts = [x['previous'] for x in evaluation.get('history', [])
                if x.get('name') == 'grounding' and isinstance(x.get('previous'), dict)]
    attempts.append(evaluation.get('grounding') or {})
    facts_by_id = {f['fact_id']: dict(f) for f in facts}
    keys = {f['fact_id']: dict(f) for f in key_facts}
    # Only reuse judgments of the same frozen statement and citations.
    for attempt in attempts:
        for row in attempt.get('facts', []):
            if (row.get('fact_id') in evaluation.get('grounding_consistency_repairs', {})
                    and attempt is not evaluation.get('grounding')):
                continue
            target = facts_by_id.get(row.get('fact_id'))
            if target is None or row.get('statement') != target['statement'] or row.get('citations') != target['citations']:
                continue
            for name in ('faithfulness', 'citation_support'):
                assessment = row.get(name) or {}
                if target.get(name, {}).get('status') != 'scored' and assessment.get('status') == 'scored':
                    target[name] = assessment
        for row in attempt.get('key_facts', []):
            target = keys.get(row.get('fact_id'))
            if target is not None and row.get('statement') == target['statement']:
                if target.get('status') != 'scored' and row.get('status') == 'scored':
                    target.update(row)
    missing = {'score': None, 'partial': None, 'reason': '', 'evidence': [], 'status': 'missing', 'eligible': True}
    for fact in facts_by_id.values():
        for name in ('faithfulness', 'citation_support'):
            fact.setdefault(name, dict(missing))
    for fact in keys.values():
        if 'status' not in fact:
            fact.update(missing)
    return facts_by_id, keys


def compression_complete(evaluation):
    rubric = evaluation.get('rubrics', {}).get('summary', {}).get('overall', {})
    grounding = evaluation.get('grounding', {}).get('summary', {})
    return bool(rubric.get('scoring_coverage') == 1 and evaluation.get('facts', {}).get('status') == 'ok'
        and all(grounding.get(k, {}).get('scoring_coverage') == 1
                or grounding.get(k, {}).get('eligible') == 0
                for k in ('faithfulness', 'citation_support', 'key_fact_coverage')))


async def evaluate_compression(root):
    transport = JudgeTransport(root)
    judge = ResearchJudge(transport)
    cases = {str(x['id']): x for x in json.loads((root/'datasets/drb2_cases.json').read_text())}
    slots = asyncio.Semaphore(4)

    async def one(path):
        async with slots:
            record = json.loads(path.read_text())
            report = record['report']; case = cases[str(record['case_id'])]
            evaluation = record.setdefault('evaluation', {})
            evaluation.setdefault('recovery_protocol', {'version': 1, 'first_valid_by_attempt_order': True,
                'judge_thinking': False, 'json_object': True, 'batch_size': 3,
                'original_evaluation_sha256': hashlib.sha256(json.dumps(evaluation, sort_keys=True).encode()).hexdigest()})
            items = recovered_rubrics(evaluation)
            expected = _normalise_rubric(case['rubric'])
            # History may already fill every gap. Persist its frozen map even if
            # no new request is necessary, otherwise the stale summary survives.
            restored = [items.get(r['id'], {**r, 'status': 'missing'}) for r in expected]
            evaluation['rubrics'] = {**evaluation.get('rubrics', {}), 'items': restored,
                                     'summary': summarize_rubrics(restored)}

            def save():
                evaluation['complete'] = compression_complete(evaluation)
                write_json(path, record)
                print('EVAL', path.name, 'complete', evaluation['complete'],
                    'rubric', evaluation.get('rubrics',{}).get('summary',{}).get('overall',{}).get('scoring_coverage'), flush=True)

            def check_provider():
                if transport.blocked:
                    raise RuntimeError(transport.blocked)

            save()
            for batch_size in (3, 1, 1, 1):
                pending = [r for r in expected if items.get(r['id'],{}).get('status') != 'scored']
                if not pending:
                    break
                for start in range(0, len(pending), batch_size):
                    check_provider()
                    batch = pending[start:start+batch_size]
                    response = await judge.judge_rubrics(case['query'], report['content'], batch, case.get('blocked'))
                    for row in response['items']:
                        items[row['id']] = row
                    evaluation['rubrics'] = {**response, 'items': [items.get(r['id'], {**r, 'status':'missing'}) for r in expected]}
                    evaluation['rubrics']['summary'] = summarize_rubrics(evaluation['rubrics']['items'])
                    save()

            for _ in range(3):
                if evaluation.get('facts',{}).get('status') == 'ok':
                    break
                check_provider()
                evaluation['facts'] = await judge.extract_facts(case['query'], report['content'])
                save()
            if evaluation.get('facts',{}).get('status') != 'ok':
                return
            facts = evaluation['facts']['facts']; key_facts = record.get('key_facts', [])
            fact_map, key_map = recovered_grounding(evaluation, facts, key_facts)

            def save_grounding():
                rows = [fact_map[f['fact_id']] for f in facts]
                keys = [key_map[f['fact_id']] for f in key_facts]
                evaluation['grounding'] = {'facts': rows, 'key_facts': keys,
                    'summary': summarize_grounding(rows, keys), 'protocol': 'repair_only_missing_v1'}
                save()

            for batch_size in (3, 1, 1, 1):
                pending = [f for f in facts if any(fact_map[f['fact_id']].get(k,{}).get('status') != 'scored'
                                                   for k in ('faithfulness','citation_support'))]
                for start in range(0, len(pending), batch_size):
                    check_provider()
                    response = await judge.judge_grounding(case['query'], report['content'], report['sources'],
                                                           pending[start:start+batch_size], [])
                    for row in response['facts']:
                        for metric in ('faithfulness', 'citation_support'):
                            current = fact_map[row['fact_id']][metric]
                            if current.get('status') != 'scored':
                                fact_map[row['fact_id']][metric] = row[metric]
                    save_grounding()
                missing_keys = [f for f in key_facts if key_map[f['fact_id']].get('status') != 'scored']
                for fact in missing_keys:
                    check_provider()
                    response = await judge.judge_grounding(case['query'], report['content'], report['sources'], [], [fact])
                    if response['key_facts']:
                        key_map[fact['fact_id']] = response['key_facts'][0]
                    save_grounding()
                if all(v.get(k,{}).get('status') == 'scored' for v in fact_map.values()
                       for k in ('faithfulness','citation_support')) and all(v.get('status') == 'scored' for v in key_map.values()):
                    break
            save_grounding()

    paths = sorted((root/'records/compression').glob('*.json'))
    results = await asyncio.gather(*(one(p) for p in paths), return_exceptions=True)
    complete = sum(bool(json.loads(p.read_text()).get('evaluation',{}).get('complete')) for p in paths)
    errors = [f'{type(x).__name__}: {str(x)[:150]}' for x in results if isinstance(x, BaseException)]
    status(root, 'compression_evaluation', state='complete' if complete == 20 else 'incomplete',
           complete=complete, planned=20, errors=errors, provider_blocked=transport.blocked)
    await transport.client.close()
    if errors:
        raise RuntimeError(f'Compression evaluation incomplete: {errors[:2]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare','generate','evaluate'])
    parser.add_argument('--source', type=Path, default=ROOT/'outputs/ima_qwen38_20261110_resume05')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/03_context_compression_27b/run')
    parser.add_argument('--endpoint', default='http://127.0.0.1:8101/v1')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.source.resolve(), args.output.resolve())
        return
    args.output.mkdir(parents=True,exist_ok=True)
    lock = (args.output/f'{args.mode}.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if args.mode == 'generate':
            asyncio.run(generate(args.output, args.endpoint))
        else:
            asyncio.run(evaluate_compression(args.output))
    except BaseException as exc:
        status(args.output, args.mode, state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
               error_type=type(exc).__name__, error=str(exc)[:200])
        raise


if __name__ == '__main__':
    main()
