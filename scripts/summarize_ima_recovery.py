"""Read recovery records without merging or rewriting any assessments."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.experiment_results import summarize_records, render_report, _review_samples, bootstrap_by_case
from evaluation.experiment_runtime import write_json
from scripts.recover_ima_jobs import now


def export(root):
    records = []
    for path in sorted((root / 'records').rglob('*.json')):
        record = json.loads(path.read_text())
        records.append({**record, 'record_path': str(path.relative_to(root))})
    summary = summarize_records(records)
    summary['updated_at'] = now()
    summary['recovery_scope'] = 'Finish technical report generation and full compression assessment.'
    summary['full_evaluation_counts'] = {
        dataset: sum(bool(r.get('evaluation', {}).get('complete')) for r in records if r['dataset'] == dataset)
        for dataset in ('tech', 'compression')}
    summary['generation_counts'] = {
        dataset: sum(r['status'] == 'completed' for r in records if r['dataset'] == dataset)
        for dataset in ('tech', 'compression')}
    summary['requested_work_complete'] = (summary['generation_counts']['tech'] == 120
                                         and summary['full_evaluation_counts']['compression'] == 20)
    # Historical tech quality scores were not rerun by this recovery operation.
    summary['tech_evaluation_note'] = 'Inherited partial tech evaluations are historical; not rerun or completed in this recovery.'
    summary['fact_eligibility'] = {
        'protocol': 'Blind scope classification applied to both arms; corpus/report metadata excluded from external factual metrics.',
        'excluded': [{'case_id': r['case_id'], 'method': r['method'],
                      'facts': r.get('evaluation', {}).get('facts', {}).get('excluded_non_external_statements', [])}
                     for r in records if r['dataset'] == 'compression'],
        'human_reviewed': False,
    }
    compression = {(r['case_id'], r['method']): r for r in records if r['dataset'] == 'compression'}
    for dimension in ('info_recall', 'analysis', 'presentation'):
        values = []
        for pair in summary['compression_paired']['pairs']:
            rows = [compression[(pair['case_id'], method)] for method in ('compression_on', 'compression_off')]
            counts = [r.get('evaluation', {}).get('rubrics', {}).get('summary', {}).get('dimensions', {}).get(dimension, {}) for r in rows]
            if all(c.get('scoring_coverage') == 1 and c.get('rate') is not None for c in counts):
                values.append((pair['case_id'], counts[0]['rate'] - counts[1]['rate']))
        summary['compression_paired']['quality_delta_on_minus_off'][f'rubric_{dimension}'] = bootstrap_by_case(values)
    output = root / 'results'
    output.mkdir(exist_ok=True)
    write_json(output / 'summary.json', summary)
    title = ('工作已完成。' if summary['requested_work_complete'] else '运行中快照，尚未完成全部工作。')
    excluded = sum(len(r['facts']) for r in summary['fact_eligibility']['excluded'])
    note = (f'外部事实指标排除 {excluded} 条报告/证据目录说明，A/B 使用相同的盲评分类口径；'
            '原始抽取、分类理由及变更前记录保留。尚未经人工复核。\n\n'
            '开发集本轮仅补齐报告；表中开发集已有质量判分继承自历史记录，覆盖不完整，'
            '不能视为本轮已完成的四系统质量评测。\n\n')
    (output / 'RESULTS.md').write_text(title + '\n\n' + note + render_report(summary), encoding='utf-8')
    (output / 'audit_review.jsonl').write_text(''.join(
        json.dumps(row, ensure_ascii=False) + '\n' for row in _review_samples(
            [r for r in records if r['dataset'] == 'compression'])), encoding='utf-8')
    columns = ['case_id', 'method', 'complete', 'snapshot_hash', 'actual_input_tokens',
               'output_tokens', 'wall_seconds', 'faithfulness', 'citation_support',
               'key_fact_coverage', 'info_recall', 'analysis', 'presentation']
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for record in records:
        if record['dataset'] != 'compression':
            continue
        evaluation = record.get('evaluation', {})
        usage = record['report'].get('runtime_metrics', {})
        row = {k: record.get(k) for k in ('case_id', 'method', 'snapshot_hash', 'wall_seconds')}
        row.update(complete=evaluation.get('complete', False),
                   actual_input_tokens=usage.get('input_tokens') if usage.get('usage_estimated') is False else None,
                   output_tokens=usage.get('output_tokens'))
        for name in ('faithfulness', 'citation_support', 'key_fact_coverage'):
            row[name] = evaluation.get('grounding', {}).get('summary', {}).get(name, {}).get('rate')
        for name in ('info_recall', 'analysis', 'presentation'):
            row[name] = evaluation.get('rubrics', {}).get('summary', {}).get('dimensions', {}).get(name, {}).get('rate')
        writer.writerow(row)
    (output / 'compression_per_report.csv').write_text(stream.getvalue(), encoding='utf-8-sig')
    report_index = ['# 开发集报告索引', '',
        f"已生成 {summary['generation_counts']['tech']}/120 份；本索引仅表示报告生成状态，开发集质量评测未在本次恢复中重跑。", '',
        '| 题目 | 方法 | 状态 | 用时（秒） | 报告正文 |', '|---|---|---|---:|---|']
    for record in records:
        if record['dataset'] != 'tech':
            continue
        artifact = record.get('generation_artifact_dir')
        directory = root / artifact if artifact else root / 'generation/tech' / record['case_id'] / record['method']
        report = directory / 'report.md'
        link = f'[报告]({report})' if report.exists() else f"[记录]({root / record['record_path']})"
        report_index.append(f"| {record['case_id']} | {record['method']} | {record['status']} "
                            f"| {record.get('wall_seconds', '—')} | {link} |")
    (output / 'DEVELOPMENT_REPORTS.md').write_text('\n'.join(report_index) + '\n', encoding='utf-8')
    print(json.dumps({'generation': summary['generation_counts'],
                      'fully_evaluated': summary['full_evaluation_counts'],
                      'requested_work_complete': summary['requested_work_complete']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    export(parser.parse_args().output.resolve())
