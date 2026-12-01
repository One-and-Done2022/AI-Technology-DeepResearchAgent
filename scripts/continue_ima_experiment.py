#!/usr/bin/env python3
"""Continue a prior IMA run in compression, DRB-II, then tech order."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ima_experiment import Experiment, code_hash, write_json
from evaluation.experiment_budget import BudgetLedger


def link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    if source.exists() and not destination.exists():
        shutil.copytree(source, destination, copy_function=link_or_copy)


def search_results_unavailable(source: Path, record: dict) -> bool:
    """Retry research reports whose recorded web searches returned no usable results."""
    method = record.get('method', '')
    if method in {'direct_llm', 'compression_off', 'compression_on'}:
        return False
    dataset, case_id = record.get('dataset'), str(record.get('case_id'))
    access = source / 'generation' / dataset / case_id / method / 'tool_access.jsonl'
    if not access.exists():
        return False
    rows = []
    for line in access.read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get('tool') == 'web_search':
            rows.append(row)
    if not rows:
        return False
    has_result = any((row.get('raw_result') or {}).get('results') for row in rows)
    has_quota_error = any(
        'quota' in str((row.get('raw_result') or {}).get('error', '')).lower()
        or 'not have enough money' in str((row.get('raw_result') or {}).get('error', '')).lower()
        for row in rows
    )
    return not has_result or has_quota_error


def prepare_continuation(source: Path, target: Path) -> None:
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f'Continuation output already exists and is not empty: {target}')
    target.mkdir(parents=True, exist_ok=True)
    old_manifest = json.loads((source / 'manifest.json').read_text())
    budget_summary = source / 'budget_summary.json'
    if budget_summary.exists():
        old_budget = json.loads(budget_summary.read_text())
    else:
        old_budget = BudgetLedger(source / 'budget.jsonl', limit_cny=None,
                                  judge_input_per_m=3, judge_output_per_m=9,
                                  search_per_call=0.036).snapshot()
    datasets = target / 'datasets'
    datasets.mkdir(exist_ok=True)
    for path in (source / 'datasets').iterdir():
        if path.is_file():
            link_or_copy(str(path), str(datasets / path.name))

    manifest = {
        'run_id': target.name,
        'started_at': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'deadline': None,
        'no_task_timeout': True,
        'external_budget_cny_total': None,
        'budget_cny_this_run': None,
        'carry_estimated_spend_cny': old_budget.get('conservative_spent', 0.0),
        'model': old_manifest['model'],
        'revision': old_manifest['revision'],
        'thinking': old_manifest['thinking'],
        'judge_model': old_manifest['judge_model'],
        'judge_input_price_cny_per_m': old_manifest['judge_input_price_cny_per_m'],
        'judge_output_price_cny_per_m': old_manifest['judge_output_price_cny_per_m'],
        'bocha_web_search_cny_per_call': old_manifest['bocha_web_search_cny_per_call'],
        'source_run_id': old_manifest['run_id'],
        'source_code_hash': old_manifest['code_hash'],
        'accepted_source_identities': list({
            (identity.get('run_id'), identity.get('code_hash')): identity
            for identity in ([
                {'run_id': old_manifest['run_id'], 'code_hash': old_manifest['code_hash']},
                {'run_id': old_manifest.get('source_run_id'), 'code_hash': old_manifest.get('source_code_hash')},
            ] + old_manifest.get('accepted_source_identities', []))
            if identity.get('run_id') and identity.get('code_hash')
        }.values()),
        'code_hash': code_hash(),
        'drb_revision': old_manifest['drb_revision'],
        'drb_sha': old_manifest['drb_sha'],
        'continuation_order': ['compression_generation_and_evaluation',
                               'drb2_generation_and_evaluation',
                               'tech_generation_and_evaluation'],
        'failed_task_time_limit': None,
        'elapsed_time_recording': True,
        'search_preflight': old_manifest.get('search_preflight'),
        'status': 'ready_for_resume',
    }
    write_json(target / 'manifest.json', manifest)

    # Reuse only completed reports. Failed records remain solely in the source run.
    retry_cases: set[tuple[str, str]] = set()
    for record_path in (source / 'records').rglob('*.json'):
        try:
            record = json.loads(record_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if record.get('status') != 'completed':
            continue
        if search_results_unavailable(source, record):
            retry_cases.add((record.get('dataset', ''), str(record.get('case_id'))))
            continue
        if record.get('dataset') == 'compression':
            pair_root = source / 'compression_inputs' / str(record.get('case_id'))
            facts_path = pair_root / 'key_facts.json'
            snapshot_path = pair_root / 'snapshot.json'
            base_record = source / 'records' / 'drb2' / f"{record.get('case_id')}__evidence_agent.json"
            base_bad = False
            if base_record.exists():
                base_bad = search_results_unavailable(source, json.loads(base_record.read_text()))
            facts_ok = False
            if facts_path.exists():
                try:
                    facts_ok = json.loads(facts_path.read_text()).get('status') == 'ok'
                except json.JSONDecodeError:
                    pass
            if base_bad or not snapshot_path.exists() or not facts_ok:
                retry_cases.add(('compression', str(record.get('case_id'))))
                continue
        # Re-score all retained reports under the now-available Judge API.
        record['evaluation'] = {}
        relative = record_path.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, record)
        dataset = record['dataset']
        case_id = str(record['case_id'])
        method = record['method']
        variant = method.removeprefix('compression_') if dataset == 'compression' else method
        copy_tree(source / 'generation' / dataset / case_id / variant,
                  target / 'generation' / dataset / case_id / variant)

    # Preserve frozen evidence only for valid compression inputs. Invalid inputs are rebuilt.
    for case_dir in (source / 'compression_inputs').iterdir():
        if case_dir.is_dir() and ('compression', case_dir.name) not in retry_cases:
            copy_tree(case_dir, target / 'compression_inputs' / case_dir.name)

    copy_tree(source / 'tool_cache_v2_summary', target / 'tool_cache_v2_summary')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='outputs/ima_qwen38_20261110_retry02')
    parser.add_argument('--output', default='outputs/ima_qwen38_20261110_resume03')
    parser.add_argument('--search-price', type=float, default=0.036)
    args = parser.parse_args()
    source, target = Path(args.source).resolve(), Path(args.output).resolve()
    if not (target / 'manifest.json').exists():
        prepare_continuation(source, target)
    else:
        existing = json.loads((target / 'manifest.json').read_text())
        source_manifest = json.loads((source / 'manifest.json').read_text())
        if existing.get('source_run_id') != source_manifest.get('run_id'):
            raise RuntimeError(f'Existing output belongs to another source run: {target}')
    args.no_task_timeout = True
    experiment = Experiment(args)
    experiment.run = experiment.run
    import asyncio
    asyncio.run(experiment.run())


if __name__ == '__main__':
    main()
