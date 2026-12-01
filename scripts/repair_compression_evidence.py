"""Repair missing assessments using exact text references, without changing scores."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import recover_ima_jobs as recovery
from evaluation.research_judge import ResearchJudge, summarize_rubrics, summarize_grounding


def catalogue(text, prefix, entries):
    """Partition text losslessly; each returned reference names an exact substring."""
    rows = []
    for line in text.splitlines(keepends=True):
        for start in range(0, len(line), 800):
            chunk = line[start:start + 800]
            if not chunk.strip():
                continue
            ref = f'{prefix}{len(entries) + 1:05d}'
            entries[ref] = chunk
            rows.append({'ref': ref, 'text': chunk})
    return rows


def reference_payload(payload):
    payload = json.loads(json.dumps(payload))
    report_refs, source_refs = {}, {}
    if isinstance(payload.get('report'), str):
        payload['report'] = catalogue(payload['report'], 'R', report_refs)
    for source in payload.get('sources', []):
        text_refs = {}
        source['text'] = catalogue(source['text'], f'E{len(source_refs) + 1}_', text_refs)
        source_refs[source['source_id']] = text_refs
    return payload, report_refs, source_refs


def expand_references(value, report_refs, source_refs):
    """Unknown/cross-source refs remain invalid for ResearchJudge to reject."""
    value = json.loads(json.dumps(value))

    def resolve(item, refs):
        if isinstance(item, str):
            return refs.get(item, item)
        if isinstance(item, dict):
            reference = item.get('ref')
            if isinstance(reference, str) and reference in refs:
                return refs[reference]
            return item.get('text', '')
        return item

    for key in ('items', 'key_facts'):
        for row in value.get(key, []):
            if isinstance(row, dict) and isinstance(row.get('evidence'), list):
                row['evidence'] = [resolve(q, report_refs) for q in row['evidence']]
    for row in value.get('facts', []):
        if not isinstance(row, dict):
            continue
        for name in ('faithfulness', 'citation_support'):
            assessment = row.get(name)
            if not isinstance(assessment, dict) or not isinstance(assessment.get('evidence'), list):
                continue
            for quote in assessment['evidence']:
                if isinstance(quote, dict) and 'quote' in quote:
                    refs = source_refs.get(quote.get('source_id'), {})
                    quote['quote'] = resolve(quote['quote'], refs)
    return value


class ReferenceTransport(recovery.JudgeTransport):
    evidence_format_instructions = (
        ' FINAL EVIDENCE FORMAT: rubric items and key_facts use evidence=["R00001"] '
        '(report passage IDs only). Fact faithfulness/citation_support use '
        'evidence=[{"source_id":"S1","quote":"E1_00001"}] '
        '(source passage IDs only, NEVER report R IDs). Do not paraphrase or copy long quotes. '
        'The original exact text will be restored from these IDs and validated. '
        'All evidence must be arrays, scores integer, partial boolean. Return ALL input IDs.'
    )

    async def __call__(self, system, user, max_tokens):
        payload = json.loads(user)
        if not any(key in payload for key in ('rubric', 'facts', 'key_facts')):
            return await super().__call__(system, user, max_tokens)
        payload, report_refs, source_refs = reference_payload(payload)
        assessment = {'score': 'integer 0 or 1', 'partial': 'boolean',
                      'reason': 'specific explanation', 'evidence': 'array of permitted passage references'}
        if 'rubric' in payload:
            payload['required_output'] = {'items': [
                {'id': row['id'], 'dimension': row['dimension'], **assessment,
                 'score': 'integer -1, 0 or 1'} for row in payload['rubric']]}
        elif 'facts' in payload:
            payload['required_output'] = {'facts': [
                {'fact_id': row['fact_id'], 'faithfulness': dict(assessment),
                 'citation_support': dict(assessment)} for row in payload['facts']]}
        elif 'key_facts' in payload:
            payload['required_output'] = {'key_facts': [
                {'fact_id': row['fact_id'], **assessment} for row in payload['key_facts']]}
        instruction = (
            ' The report and source text are now lossless lists of {ref,text} passages. '
            'For report evidence return reference IDs in the evidence array, e.g. ["R00001"]. '
            'For source evidence use [{"source_id":"S1","quote":"E1_00001"}]. '
            'Choose only passages that actually support your reasoning; a matching word is insufficient. '
            'Use as many passages as needed, including distinct passages for distinct conditions. '
            'Never translate, rewrite, or invent a reference. Use [] if no relevant evidence exists. '
            'All original criteria, source restrictions and strict binary scoring remain in force. '
            'Return each supplied ID and dimension exactly, with integer score and boolean partial.'
        )
        result = await super().__call__(system + instruction,
                                        json.dumps(payload, ensure_ascii=False), max_tokens)
        value = result['value']
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return result
        if isinstance(value, dict):
            result['value'] = expand_references(value, report_refs, source_refs)
        return result


async def replay_reference_calls(root):
    """Recover already-paid, exact-reference judgments; no external calls here."""
    records = {}
    for path in sorted((root / 'records/compression').glob('*.json')):
        record = json.loads(path.read_text())
        entries = {}
        identity = json.dumps(catalogue(record['report']['content'], 'R', entries), ensure_ascii=False)
        records[(record['report']['query'], identity)] = (path, record)
    calls = []
    for path in (root / 'judge_calls').glob('*.json'):
        call = json.loads(path.read_text())
        if call.get('status') == 'success' and 'lists of {ref,text}' in call['request']['messages'][0]['content']:
            calls.append(call)
    recovered = 0
    for call in sorted(calls, key=lambda x: x['started_at']):
        payload = json.loads(call['request']['messages'][1]['content'])
        identity = json.dumps(payload.get('report'), ensure_ascii=False)
        pair = records.get((payload.get('query'), identity))
        if pair is None:
            continue
        path, record = pair
        evaluation = record['evaluation']
        report_refs = {row['ref']: row['text'] for row in payload['report']}
        source_refs = {source['source_id']: {row['ref']: row['text'] for row in source['text']}
                       for source in payload.get('sources', [])}
        try:
            raw = json.loads(call['response']['choices'][0]['message']['content'])
            value = expand_references(raw, report_refs, source_refs)
        except (ValueError, TypeError, KeyError):
            continue

        async def cached_response(system, user, max_tokens):
            return {'value': value, 'usage': {}}

        judge = ResearchJudge(cached_response)
        if 'rubric' in payload:
            result = await judge.judge_rubrics(payload['query'], record['report']['content'],
                                               payload['rubric'], payload.get('blocked'))
            current = {row['id']: row for row in evaluation['rubrics']['items']}
            for row in result['items']:
                if current.get(row['id'], {}).get('status') != 'scored' and row.get('status') == 'scored':
                    current[row['id']] = {**row, 'recovered_call_id': call['id']}
                    recovered += 1
            evaluation['rubrics']['items'] = list(current.values())
            evaluation['rubrics']['summary'] = summarize_rubrics(list(current.values()))
        else:
            result = await judge.judge_grounding(payload['query'], record['report']['content'],
                record['report']['sources'], payload.get('facts', []), payload.get('key_facts', []))
            grounding = evaluation.get('grounding') or {}
            facts = {row['fact_id']: row for row in grounding.get('facts', [])}
            keys = {row['fact_id']: row for row in grounding.get('key_facts', [])}
            for row in result['facts']:
                target = facts.get(row['fact_id'])
                if target is None or target['statement'] != row['statement'] or target['citations'] != row['citations']:
                    continue
                for metric in ('faithfulness', 'citation_support'):
                    if target.get(metric, {}).get('status') != 'scored' and row[metric].get('status') == 'scored':
                        target[metric] = {**row[metric], 'recovered_call_id': call['id']}
                        recovered += 1
            for row in result['key_facts']:
                target = keys.get(row['fact_id'])
                if (target and target['statement'] == row['statement'] and target.get('status') != 'scored'
                        and row.get('status') == 'scored'):
                    target.update(row, recovered_call_id=call['id'])
                    recovered += 1
            if facts:
                grounding.update(facts=list(facts.values()), key_facts=list(keys.values()),
                    summary=summarize_grounding(list(facts.values()), list(keys.values())))
                evaluation['grounding'] = grounding
    for path, record in records.values():
        record['evaluation']['complete'] = recovery.compression_complete(record['evaluation'])
        recovery.write_json(path, record)
    recovery.write_json(root / 'reference_replay_status.json', {
        'updated_at': recovery.now(), 'calls_replayed': len(calls), 'assessments_recovered': recovered,
        'external_calls': 0, 'criteria': 'same exact-quote validator; valid scores never replaced'})
    print('OFFLINE REPLAY', len(calls), 'calls, recovered', recovered, 'assessments', flush=True)


async def run(root):
    # A citation cannot fully support a fact rejected against the superset of sources.
    # Reassess the contradictory pair jointly and retain both old decisions for audit.
    for path in (root / 'records/compression').glob('*.json'):
        record = json.loads(path.read_text())
        evaluation = record.get('evaluation', {})
        grounding = evaluation.get('grounding', {})
        changed = False
        for fact in grounding.get('facts', []):
            if (fact.get('faithfulness', {}).get('score') == 0
                    and fact.get('citation_support', {}).get('score') == 1):
                evaluation.setdefault('grounding_consistency_repairs', {})[fact['fact_id']] = {
                    'at': recovery.now(), 'previous_faithfulness': fact['faithfulness'],
                    'previous_citation_support': fact['citation_support'],
                    'reason': 'Contradictory pair from different attempts; rejudge jointly.'}
                for metric in ('faithfulness', 'citation_support'):
                    fact[metric] = {'score': None, 'partial': None, 'reason': '', 'evidence': [],
                                    'status': 'invalid', 'eligible': True,
                                    'error': 'Contradictory cross-attempt assessments'}
                changed = True
        if changed:
            grounding['summary'] = summarize_grounding(grounding['facts'], grounding.get('key_facts', []))
            evaluation['complete'] = False
            recovery.write_json(path, record)
    await replay_reference_calls(root)
    transport = ReferenceTransport(root)
    try:
        for path in (root / 'records/compression').glob('*.json'):
            record = json.loads(path.read_text())
            evaluation = record.get('evaluation', {})
            grounding = evaluation.get('grounding', {})
            candidates = [fact for fact in grounding.get('facts', [])
                          if fact.get('faithfulness', {}).get('status') != 'scored'
                          and any(word in fact['statement'].lower()
                                  for word in ('provided evidence', 'provided sources',
                                               'not found in evidence', 'are described based'))]
            if not candidates:
                continue
            result = await transport(
                'Classify the supplied extracted statements for metric eligibility. '
                'Use report_metadata ONLY for statements solely about the report itself or '
                'which evidence the supplied catalogue contains or lacks. Use external_fact '
                'for claims about the outside world, including negative external facts. '
                'Do not consider previous scores. Preserve every fact_id. Return JSON '
                '{"items":[{"fact_id":"actual ID","kind":"report_metadata or external_fact",'
                '"reason":"specific explanation"}]}.',
                json.dumps({'statements': [{'fact_id': f['fact_id'], 'statement': f['statement']}
                                           for f in candidates]}, ensure_ascii=False), 2000)
            value = result['value']
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    continue
            items = value.get('items', [])
            by_id = {f['fact_id']: f for f in candidates}
            excluded = []
            for item in items:
                if (isinstance(item, dict) and item.get('fact_id') in by_id
                        and item.get('kind') == 'report_metadata' and item.get('reason')):
                    excluded.append({**by_id.pop(item['fact_id']),
                                     'eligibility_review': item, 'status': 'not_applicable'})
            if excluded:
                excluded_ids = {f['fact_id'] for f in excluded}
                extraction = evaluation['facts']
                extraction.setdefault('excluded_non_external_statements', []).extend(excluded)
                extraction['facts'] = [f for f in extraction['facts'] if f['fact_id'] not in excluded_ids]
                extraction['eligibility_protocol'] = 'External factual claims only; report metadata listed separately, not scored.'
                grounding['facts'] = [f for f in grounding['facts'] if f['fact_id'] not in excluded_ids]
                grounding['summary'] = summarize_grounding(grounding['facts'], grounding.get('key_facts', []))
                evaluation['complete'] = recovery.compression_complete(evaluation)
                recovery.write_json(path, record)
                print('ELIGIBILITY', path.name, 'metadata excluded', sorted(excluded_ids), flush=True)
    finally:
        await transport.client.close()
    for path in (root / 'records/compression').glob('*.json'):
        record = json.loads(path.read_text())
        evaluation = record.setdefault('evaluation', {})
        if recovery.compression_complete(evaluation):
            continue
        evaluation['reference_repair_protocol'] = {
            'version': 1, 'started_at': recovery.now(),
            'note': 'Same judging criteria; exact passage references replace free-form copied quotes. '
                    'Freeze all earlier valid judgments, repair missing/invalid items only.',
        }
        recovery.write_json(path, record)
    recovery.JudgeTransport = ReferenceTransport
    await recovery.evaluate_compression(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    recovery.status(root, 'reference_repair', state='waiting_for_evaluator')
    with (root / 'evaluate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = Path(__file__)
        version = hashlib.sha256(source.read_bytes()).hexdigest()
        copied = root / 'code_snapshot' / 'repairs' / version / source.name
        copied.parent.mkdir(parents=True, exist_ok=True)
        copied.write_bytes(source.read_bytes())
        recovery_source = Path(recovery.__file__)
        (copied.parent / recovery_source.name).write_bytes(recovery_source.read_bytes())
        recovery.write_json(root / 'reference_repair_manifest.json', {
            'started_at': recovery.now(), 'script_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'protocol': 'exact_passage_references_v1', 'judge_thinking': False,
        })
        recovery.status(root, 'reference_repair', state='running')
        try:
            asyncio.run(run(root))
            status = json.loads((root / 'compression_evaluation_status.json').read_text())
            recovery.status(root, 'reference_repair', **{k: status[k] for k in ('state', 'complete', 'planned', 'errors')})
        except Exception as exc:
            recovery.status(root, 'reference_repair', state='failed', error_type=type(exc).__name__)
            raise


if __name__ == '__main__':
    main()
