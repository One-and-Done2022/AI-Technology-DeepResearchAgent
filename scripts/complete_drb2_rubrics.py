"""Complete only missing DRB-II rubric scores; freeze the latest valid scores."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.experiment_runtime import write_json, stable_hash
from evaluation.research_judge import ResearchJudge, _normalise_rubric, summarize_rubrics
from scripts.recover_ima_jobs import now
from scripts.repair_compression_evidence import ReferenceTransport, catalogue, expand_references
from scripts.summarize_drb2_partial_rubrics import (METHODS, DIMENSIONS, aggregate,
                                                   counts, select_assessments, percent)
from src.utils.env_config import get_env

CALL_CONTEXT = ContextVar('drb2_completion_context', default=None)


def normalize_response(value, rubric, report):
    """Normalize unambiguous keyed-ID output; leave ambiguous output invalid."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if not isinstance(value, dict):
        return value
    expected = {r['id']:r for r in rubric}
    rows = value.get('items')
    if rows is None and isinstance(value.get('rubric'), list):
        rows = value['rubric']
    if rows is None:
        rows = {key:row for key,row in value.items() if key in expected and isinstance(row,dict)}
    if isinstance(rows, dict):
        expanded = []
        for key,row in rows.items():
            if key not in expected or not isinstance(row,dict):
                continue
            # A conflicting explicit ID must not be silently repaired.
            if row.get('id',key) != key:
                continue
            expanded.append({'id':key,'dimension':expected[key]['dimension'],**row})
        rows = expanded
    if not isinstance(rows,list):
        return value
    refs = {};catalogue(report,'R',refs)
    return expand_references({**value,'items':rows},refs,{})


class CompletionTransport(ReferenceTransport):
    evidence_format_instructions = ReferenceTransport.evidence_format_instructions + (
        ' Give short specific reasons. A missing requirement has score 0 and evidence=[]; '
        'partial=true only if some of the required content is present. Never invent evidence '
        'to justify a 0 score. An unchanged score of 0 is a valid completed judgment. '
        'Use only exact supplied rubric IDs and dimensions, not example IDs.'
    )

    def __init__(self, root):
        super().__init__(root)
        self.model = get_env('DEEPSEEK_MODEL')

    async def __call__(self, system, user, max_tokens):
        if get_env('DEEPSEEK_MODEL') != self.model:
            raise ValueError('Judge model changed during run')
        start = time.monotonic()
        trace = {'started_at': now(), 'context': CALL_CONTEXT.get(),
                 'system_hash': stable_hash(system), 'input_hash': stable_hash(user)}
        try:
            result = await super().__call__(system, user, max_tokens)
            payload = json.loads(user)
            if 'rubric' in payload:
                result['value'] = normalize_response(result['value'],payload['rubric'],payload['report'])
            trace.update(status='completed', result=result)
            return result
        except Exception as exc:
            trace.update(status='failed', error_type=type(exc).__name__)
            raise
        finally:
            trace['elapsed_seconds'] = round(time.monotonic() - start, 3)
            write_json(self.root/'batch_calls'/f'{uuid.uuid4().hex}.json', trace)


def prepare(source, root):
    manifest_path = root/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['judge_model_requested'] != get_env('DEEPSEEK_MODEL'):
            raise ValueError('Judge identity differs from prepared run')
        return manifest
    cases = json.loads((source/'datasets/drb2_cases.json').read_text())
    hashes, reports, valid, expected = {}, {}, {}, 0
    if len(cases) != 30:
        raise ValueError('Expected the frozen 30-case subset')
    for case in cases:
        for method in METHODS:
            name = f'{case["id"]}__{method}.json'
            path = source/'records/drb2'/name
            raw = path.read_bytes(); record = json.loads(raw)
            if record.get('status') != 'completed':
                raise ValueError(f'Generation incomplete: {name}')
            selected, _ = select_assessments(record, case, False)
            initial = [dict(selected[r['id']]) for r in _normalise_rubric(case['rubric'])]
            valid[name] = {r['id']: r for r in initial if r['status'] == 'scored'}
            expected += len(initial)
            hashes[name] = hashlib.sha256(raw).hexdigest()
            reports[name] = stable_hash(record['report'])
            # Preserve pre-existing evaluation in before_completion; current
            # valid assessments are the only values frozen for the main result.
            write_json(root/'before_completion'/name, record)
            record.setdefault('evaluation', {})['rubrics'] = {
                'items': initial, 'summary': summarize_rubrics(initial),
                'completion_protocol': 'missing_only_current_valid_frozen_v1'}
            record['evaluation']['rubric_complete'] = False
            write_json(root/'records/drb2'/name, record)
    (root/'datasets').mkdir(parents=True, exist_ok=True)
    shutil.copy2(source/'datasets/drb2_cases.json', root/'datasets/drb2_cases.json')
    write_json(root/'initial_valid.json', valid)
    source_manifest = json.loads((source/'manifest.json').read_text())
    manifest = {'run_id': root.name, 'started_at': now(), 'source': str(source),
                'source_record_sha256': hashes, 'frozen_report_hashes': reports,
                'judge_model_requested': get_env('DEEPSEEK_MODEL'),
                'judge_thinking_new_calls': False, 'new_calls_json_object': True,
                'protocol': 'missing_only_current_valid_frozen_v1',
                'history_scores_used_for_completion': False,
                'generation_model': source_manifest.get('model'),
                'generation_revision': source_manifest.get('revision'),
                'drb_revision': source_manifest.get('drb_revision'),
                'expected_rubrics': expected, 'initial_scored': sum(len(v) for v in valid.values()),
                'budget_cny': None, 'task_deadline': None,
                'notes': ['Existing valid scores may include earlier thinking-mode judgments.',
                          'API model aliases do not guarantee an immutable provider backend revision.',
                          'Local GPU unused: scores use the historical external Judge protocol.',
                          'Rubric completion does not complete claim-level grounding evaluations.']}
    for name in ('complete_drb2_rubrics.py', 'repair_compression_evidence.py',
                 'recover_ima_jobs.py', 'summarize_drb2_partial_rubrics.py'):
        dest = root/'code_snapshot/scripts'/name;dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/'scripts'/name, dest)
    dest = root/'code_snapshot/evaluation/research_judge.py';dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT/'evaluation/research_judge.py', dest)
    manifest['code_snapshot_hash'] = stable_hash({str(p.relative_to(root/'code_snapshot')):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'code_snapshot').rglob('*.py')})
    write_json(manifest_path, manifest)
    return manifest


def export(root, state='running', errors=None, provider_blocked=None):
    manifest = json.loads((root/'manifest.json').read_text())
    cases = {str(c['id']): c for c in json.loads((root/'datasets/drb2_cases.json').read_text())}
    per_case = []
    for path in sorted((root/'records/drb2').glob('*.json')):
        record = json.loads(path.read_text());case = cases[str(record['case_id'])]
        selected, _ = select_assessments(record, case)
        for dimension in (*DIMENSIONS, 'overall'):
            rows = [r for r in selected.values() if dimension == 'overall' or r['dimension'] == dimension]
            per_case.append({'case_id': str(record['case_id']), 'method': record['method'],
                             'dimension': dimension, **counts(rows)})
    methods = {m:{d:aggregate([x for x in per_case if x['method']==m and x['dimension']==d])
                  for d in (*DIMENSIONS,'overall')} for m in METHODS}
    scored = sum(v['overall']['scored'] for v in methods.values())
    complete = scored == manifest['expected_rubrics']
    status = {'updated_at': now(), 'state': 'complete' if complete else state,
              'scored': scored, 'expected': manifest['expected_rubrics'],
              'missing': manifest['expected_rubrics'] - scored,
              'report_rubrics_complete': sum(v['overall']['questions_fully_scored'] for v in methods.values()),
              'reports_expected': 120, 'newly_scored': scored-manifest['initial_scored'],
              'provider_blocked': provider_blocked, 'errors': errors or []}
    write_json(root/'status.json', status)
    write_json(root/'results/summary.json', {**status, 'methods': methods, 'manifest': manifest})
    stream = io.StringIO();writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
    writer.writeheader();writer.writerows(per_case)
    (root/'results/per_case.csv').write_text(stream.getvalue(), encoding='utf-8-sig')
    lines = ['# DRB-II 30题 rubric 补全实测结果', '',
        '**已完成全部 rubric 判分。**' if complete else '**运行中：仅部分判分，不能当完整结果。**', '',
        '| 方法 | 信息满足率 | 信息覆盖率 | 分析满足率 | 分析覆盖率 | 呈现满足率 | 呈现覆盖率 | 总已评/应评 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for method in METHODS:
        cells = [method]
        for d in DIMENSIONS:
            cells += [percent(methods[method][d]['macro_rate']), percent(methods[method][d]['coverage'])]
        cells += [f"{methods[method]['overall']['scored']}/{methods[method]['overall']['expected']}"]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', f"有效判分 {scored}/{manifest['expected_rubrics']}，其中原有 {manifest['initial_scored']} 条、新增 {status['newly_scored']} 条。", '',
        '每题先算满足条数/有效判分条数，再按题宏平均。部分支持计0、完整满足计1，禁止来源依赖计−1且不算满足。',
        '未完成项不计零分，覆盖率另列；只有100%覆盖后才是完整30题均值。', '',
        '这是公开分层子集的 DeepSeek 本地适配评估，不是官方榜单成绩；未完成人工复核。',
        '已有有效判分冻结，新调用显式关闭思考，可能与历史模式不同；服务商模型别名背后的版本未固定。',
        'rubric全部判齐不等于Faithfulness、引用支持等完整质量评测全部完成。',
        '报告、题目与旧判分不改写；输入输出、重试及usage保存于独立目录。', '']
    (root/'results/RESULTS.md').write_text('\n'.join(lines))
    return status


async def replay_saved_batches(root):
    """Repair only missing scores from saved responses in chronological order."""
    cases = {str(c['id']):c for c in json.loads((root/'datasets/drb2_cases.json').read_text())}
    calls = sorted([json.loads(p.read_text()) for p in (root/'batch_calls').glob('*.json')],
                   key=lambda x:x['started_at'])
    loaded = {};recovered = []
    for call in calls:
        ctx = call.get('context') or {}
        if call.get('status')!='completed' or not ctx:
            continue
        path = root/'records/drb2'/f'{ctx["case_id"]}__{ctx["method"]}.json'
        if path not in loaded:
            loaded[path]=json.loads(path.read_text())
        record=loaded[path];case=cases[ctx['case_id']]
        if stable_hash(record['report']['content'])!=ctx['report_hash']:
            raise ValueError('Saved response belongs to a different report')
        selected,_=select_assessments(record,case)
        pending=[r for r in _normalise_rubric(case['rubric']) if r['id'] in ctx['rubric_ids']
                 and selected[r['id']]['status']!='scored']
        if not pending:
            continue
        value=normalize_response(call.get('result',{}).get('value'),pending,record['report']['content'])

        async def cached(system,user,max_tokens):
            return {'value':value,'usage':{}}

        result=await ResearchJudge(cached).judge_rubrics(case['query'],record['report']['content'],pending,case.get('blocked'))
        for row in result['items']:
            if row['status']=='scored':
                selected[row['id']]={**row,'recovered_batch_started_at':call['started_at'],
                    'recovery':'keyed_ID_shape_v1','judge_thinking':False}
                recovered.append({'case_id':ctx['case_id'],'method':ctx['method'],
                                  'rubric_id':row['id'],'batch_started_at':call['started_at']})
        rows=[selected[r['id']] for r in _normalise_rubric(case['rubric'])]
        record['evaluation']['rubrics']={'items':rows,'summary':summarize_rubrics(rows),
                                       'completion_protocol':'missing_only_current_valid_frozen_v1'}
        record['evaluation']['rubric_complete']=all(r['status']=='scored' for r in rows)
    for path,record in loaded.items():
        write_json(path,record)
    write_json(root/'replay_audits'/f'{uuid.uuid4().hex}.json',
               {'at':now(),'external_calls':0,'recovered':recovered})
    print('OFFLINE_REPLAY recovered',len(recovered),'assessments',flush=True)


async def run(root):
    await replay_saved_batches(root)
    transport = CompletionTransport(root)
    judge = ResearchJudge(transport)
    cases = {str(c['id']):c for c in json.loads((root/'datasets/drb2_cases.json').read_text())}
    slots = asyncio.Semaphore(8)
    stop = asyncio.Event()

    async def heartbeat():
        while not stop.is_set():
            export(root, provider_blocked=transport.blocked)
            try:
                await asyncio.wait_for(stop.wait(), 30)
            except TimeoutError:
                pass

    async def one(path):
        async with slots:
            record = json.loads(path.read_text());case = cases[str(record['case_id'])]
            expected = _normalise_rubric(case['rubric'])
            selected, _ = select_assessments(record, case)
            evaluation = record['evaluation']

            def save():
                rows = [selected[r['id']] for r in expected]
                evaluation['rubrics'] = {'items':rows, 'summary':summarize_rubrics(rows),
                    'completion_protocol':'missing_only_current_valid_frozen_v1'}
                evaluation['rubric_complete'] = all(r['status']=='scored' for r in rows)
                write_json(path, record)

            if all(r['status']=='scored' for r in selected.values()):
                return
            print('START',path.name,'missing',sum(r['status']!='scored' for r in selected.values()),flush=True)
            for round_index, batch_size in enumerate((6, 3, 1, 1), 1):
                pending = [r for r in expected if selected[r['id']]['status']!='scored']
                if not pending:
                    break
                for start in range(0,len(pending),batch_size):
                    if transport.blocked:
                        return
                    batch = pending[start:start+batch_size]
                    token = CALL_CONTEXT.set({'case_id':str(case['id']), 'method':record['method'],
                        'rubric_ids':[r['id'] for r in batch], 'round':round_index,
                        'report_hash':stable_hash(record['report']['content'])})
                    try:
                        response = await judge.judge_rubrics(case['query'],record['report']['content'],batch,case.get('blocked'))
                    finally:
                        CALL_CONTEXT.reset(token)
                    for row in response['items']:
                        if selected[row['id']]['status']!='scored':
                            selected[row['id']] = {**row, 'completion_round':round_index,
                                'judge_model_requested':transport.model, 'judge_thinking':False}
                    save()
                print('ROUND',path.name,round_index,'scored',sum(r['status']=='scored' for r in selected.values()),'/',len(expected),flush=True)
            save()
            print('DONE',path.name,'complete',evaluation['rubric_complete'],flush=True)

    watcher = asyncio.create_task(heartbeat())
    try:
        results = await asyncio.gather(*(one(p) for p in sorted((root/'records/drb2').glob('*.json'))),return_exceptions=True)
        errors = [type(x).__name__ for x in results if isinstance(x,BaseException)]
    finally:
        stop.set();await watcher;await transport.client.close()
    state = export(root, state='incomplete',errors=errors,provider_blocked=transport.blocked)
    print('FINAL',json.dumps(state,ensure_ascii=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare','run','summary','replay'))
    parser.add_argument('--source', type=Path,
                        default=ROOT/'outputs/02_drb2_rubric_27b/source_run')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/02_drb2_rubric_27b')
    args = parser.parse_args();root = args.output.resolve();root.mkdir(parents=True, exist_ok=True)
    if args.mode=='summary':
        print(export(root));return
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(args.source.resolve(),root)
        if args.mode=='prepare':
            print(export(root));return
        source=Path(__file__);digest=hashlib.sha256(source.read_bytes()).hexdigest()
        dest=root/'code_snapshot/revisions'/digest/source.name
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        if args.mode=='replay':
            asyncio.run(replay_saved_batches(root));print(export(root));return
        asyncio.run(run(root))


if __name__=='__main__':
    main()
