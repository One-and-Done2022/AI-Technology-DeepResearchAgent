"""Summarize saved partial DRB-II assessments offline, without altering records."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.research_judge import _assessment, _normalise_rubric, _validate_quotes

METHODS = ('direct_llm', 'search_agent', 'evidence_agent', 'full_stack')
DIMENSIONS = ('info_recall', 'analysis', 'presentation')
LABELS = {'info_recall': '信息', 'analysis': '分析', 'presentation': '呈现'}


def validate_rows(attempt, expected, report, blocked):
    rows = attempt.get('items', [])
    ids = Counter(row.get('id') for row in rows if isinstance(row, dict))
    indexed = {row.get('id'): row for row in rows if isinstance(row, dict)}
    result = {}
    for criterion in expected:
        raw = indexed.get(criterion['id'])
        if not raw or raw.get('status') != 'scored':
            result[criterion['id']] = {**criterion, 'status': 'missing' if not raw else raw.get('status', 'missing'),
                                       'score': None, 'error': (raw or {}).get('error', 'No scored assessment')}
            continue
        assessment = _assessment(raw, {-1, 0, 1}, duplicate=ids[criterion['id']] > 1)
        if raw.get('dimension') != criterion['dimension'] or raw.get('text') != criterion['text']:
            assessment.update(status='invalid', score=None, error='Criterion identity mismatch')
        if assessment['score'] == -1 and not blocked:
            assessment.update(status='invalid', score=None, error='Blocked score without blocked references')
        result[criterion['id']] = {**criterion, **_validate_quotes(assessment, {'report': report}, report=True)}
    return result


def select_assessments(record, case, recover_history=False):
    expected = _normalise_rubric(case['rubric'])
    evaluation = record.get('evaluation', {})
    current = validate_rows(evaluation.get('rubrics') or {}, expected, record['report']['content'], case.get('blocked'))
    if not recover_history:
        return current, []
    attempts = [h['previous'] for h in evaluation.get('history', [])
                if h.get('name') == 'rubrics' and isinstance(h.get('previous'), dict)]
    attempts.append(evaluation.get('rubrics') or {})
    selected = dict(current)
    first_valid, scores = {}, {}
    for index, attempt in enumerate(attempts):
        for key, row in validate_rows(attempt, expected, record['report']['content'], case.get('blocked')).items():
            if row['status'] == 'scored':
                first_valid.setdefault(key, {**row, 'attempt_index': index})
                scores.setdefault(key, set()).add(row['score'])
    selected.update(first_valid)
    conflicts = [{'id': key, 'scores': sorted(values), 'selected': first_valid[key]['score']}
                 for key, values in scores.items() if len(values) > 1]
    return selected, conflicts


def counts(rows):
    scored = [r for r in rows if r['status'] == 'scored']
    passed = sum(r['score'] == 1 for r in scored)
    return {'expected': len(rows), 'scored': len(scored), 'passed': passed,
            'failed': sum(r['score'] == 0 for r in scored),
            'blocked': sum(r['score'] == -1 for r in scored),
            'missing_or_invalid': len(rows) - len(scored),
            'rate': passed / len(scored) if scored else None,
            'coverage': len(scored) / len(rows) if rows else None,
            'full_denominator_lower': passed / len(rows) if rows else None,
            'full_denominator_upper': (passed + len(rows) - len(scored)) / len(rows) if rows else None}


def aggregate(items):
    eligible = sum(x['expected'] for x in items)
    scored = sum(x['scored'] for x in items)
    passed = sum(x['passed'] for x in items)
    available = [x['rate'] for x in items if x['rate'] is not None]
    return {'macro_rate': sum(available) / len(available) if available else None,
            'questions_scored': len(available), 'questions_expected': len(items),
            'questions_fully_scored': sum(x['scored'] == x['expected'] and x['expected'] > 0 for x in items),
            'expected': eligible, 'scored': scored, 'passed': passed,
            'missing_or_invalid': eligible - scored, 'coverage': scored / eligible if eligible else None,
            'micro_rate': passed / scored if scored else None,
            'macro_full_denominator_lower': sum(x['full_denominator_lower'] for x in items) / len(items),
            'macro_full_denominator_upper': sum(x['full_denominator_upper'] for x in items) / len(items)}


def percent(value):
    return f'{value * 100:.2f}%' if value is not None else 'N/A'


def summarize(source, output):
    cases = json.loads((source / 'datasets/drb2_cases.json').read_text())
    original_hashes = {}
    loaded = {}
    for case in cases:
        for method in METHODS:
            path = source / 'records/drb2' / f'{case["id"]}__{method}.json'
            raw = path.read_bytes()
            original_hashes[path] = hashlib.sha256(raw).hexdigest()
            record = json.loads(raw)
            if record.get('status') != 'completed':
                raise ValueError(f'Generation incomplete: {path.name}')
            loaded[(str(case['id']), method)] = record
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'source': str(source),
               'dataset_revision': json.loads((source/'manifest.json').read_text()).get('drb_revision'),
               'protocol': 'Offline revalidation, strict 1 pass / 0 partial-or-fail / -1 blocked; macro by question.',
               'external_api_calls': 0, 'human_reviewed': False, 'views': {}}
    case_rows, item_rows = [], []
    for view in ('current', 'history_first_valid'):
        assessed, conflicts = {}, []
        for case in cases:
            for method in METHODS:
                record = loaded[(str(case['id']), method)]
                selected, disagreements = select_assessments(record, case, view == 'history_first_valid')
                assessed[(str(case['id']), method)] = selected
                conflicts.extend({'case_id': str(case['id']), 'method': method, **d} for d in disagreements)
                for dimension in (*DIMENSIONS, 'overall'):
                    rows = [r for r in selected.values() if dimension == 'overall' or r['dimension'] == dimension]
                    case_rows.append({'view': view, 'case_id': str(case['id']), 'method': method,
                                      'dimension': dimension, **counts(rows)})
                item_rows.extend({'view': view, 'case_id': str(case['id']), 'method': method, **r}
                                 for r in selected.values())
        methods = {method: {dimension: aggregate([r for r in case_rows if r['view'] == view
                    and r['method'] == method and r['dimension'] == dimension])
                    for dimension in (*DIMENSIONS, 'overall')} for method in METHODS}
        # Diagnostic only: same rubric IDs scored by all four methods per task.
        common = {method: {} for method in METHODS}
        for dimension in DIMENSIONS:
            by_method = {m: [] for m in METHODS}
            for case in cases:
                shared = set.intersection(*[{key for key, row in assessed[(str(case['id']), m)].items()
                    if row['status'] == 'scored' and row['dimension'] == dimension} for m in METHODS])
                for method in METHODS:
                    by_method[method].append(counts([assessed[(str(case['id']), method)][key] for key in shared]))
            for method in METHODS:
                # For common sets an empty question has undefined bounds.
                nonempty = [x for x in by_method[method] if x['expected']]
                common[method][dimension] = aggregate(nonempty) if nonempty else None
        summary['views'][view] = {'methods': methods, 'retry_score_conflicts': conflicts,
                                   'common_scored_rubrics_diagnostic': common}
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(case_rows[0]))
    writer.writeheader(); writer.writerows(case_rows)
    (output/'per_case.csv').write_text(stream.getvalue(), encoding='utf-8-sig')
    (output/'assessments.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in item_rows))
    lines = ['# DRB-II 30 题部分 rubric 实测汇总', '',
             f'数据来源：`{source}`。本地 DeepSeek 适配评估，不是官方榜单成绩。', '',
             '满足率先按题计算“满足数 / 已有效判分数”，再对有判分的题取宏平均。'
             '未评分或无效项不计零分；题数及覆盖率必须与满足率一起阅读。', '',
             '所有记录重新核验 rubric ID、维度、文本、合法分数和证据原文精确匹配。'
             '没有调用外部 API，没有修改原始报告与评分。', '']
    for view, title in [('current', '最新记录中的判分（主结果）'),
                        ('history_first_valid', '包含同份记录历史重试的首个有效判分（补充口径）')]:
        lines += [f'## {title}', '',
                  '| 方法 | 信息满足率 | 信息覆盖率（已评/应评） | 分析满足率 | 分析覆盖率（已评/应评） | 呈现满足率 | 呈现覆盖率（已评/应评） |',
                  '|---|---:|---|---:|---|---:|---|']
        for method in METHODS:
            cells = [method]
            for dimension in DIMENSIONS:
                row = summary['views'][view]['methods'][method][dimension]
                cells += [percent(row['macro_rate']), f"{percent(row['coverage'])}（{row['scored']}/{row['expected']}）"]
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines += ['', '| 方法 | 信息有分题数 | 分析有分题数 | 呈现有分题数 | 总判分覆盖 | 全部 rubric 判齐题数 |',
                  '|---|---:|---:|---:|---|---:|']
        for method in METHODS:
            group = summary['views'][view]['methods'][method];overall = group['overall']
            lines.append('| ' + ' | '.join([method] + [f"{group[d]['questions_scored']}/30" for d in DIMENSIONS]
                + [f"{overall['scored']}/{overall['expected']}（{percent(overall['coverage'])}）", f"{overall['questions_fully_scored']}/30"]) + ' |')
        lines += ['', '| 方法 | 信息全量可能范围 | 分析全量可能范围 | 呈现全量可能范围 |', '|---|---|---|---|']
        for method in METHODS:
            lines.append('| ' + ' | '.join([method] + [
                f"[{percent(summary['views'][view]['methods'][method][d]['macro_full_denominator_lower'])}, "
                f"{percent(summary['views'][view]['methods'][method][d]['macro_full_denominator_upper'])}]" for d in DIMENSIONS]) + ' |')
        lines += ['', '全量可能范围是假设所有未评分项分别不满足/满足的上下界，不是置信区间。']
        if view == 'history_first_valid':
            lines += [f"历史重试出现不同有效分数的项目共 {len(summary['views'][view]['retry_score_conflicts'])} 条，详见 summary.json。"
                      '按保存的重试顺序选择首个有效值，不按分数择优。历史上下文不独立重建，故仅作补充，不能证明统一协议完成。']
        lines.append('')
    lines += ['## 阅读边界', '',
              '- 不同方法判分覆盖的 rubric/题目不同，主表不能作为严格公平的完整排名。',
              '- summary.json 另有四方法共同已评分 rubric 的诊断汇总，交集仍可能偏向易评分项。',
              '- rubric 全部判齐不表示 Faithfulness 或其他完整质量评测已完成。',
              '- 实测与 README 中的 45%/40%/85% 规划目标分开，不替换或倒推原始评分。',
              '- 评审可能混有思考与非思考模式、重试波动，且未完成人工复核。', '']
    (output/'RESULTS.md').write_text('\n'.join(lines))
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != digest for p, digest in original_hashes.items()):
        raise RuntimeError('Source records changed while summarizing')
    print('\n'.join(lines[:22]))
    print(f'Wrote results to {output}; source hashes unchanged.')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'outputs/ima_qwen38_20261110_resume05')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/drb2_partial_rubrics_20261123')
    args = parser.parse_args()
    summarize(args.source.resolve(), args.output.resolve())
