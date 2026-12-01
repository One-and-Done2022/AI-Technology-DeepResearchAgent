"""Recovery must not replace valid scores or reuse judgments of different facts."""
from scripts.recover_ima_jobs import (compression_complete, recovered_grounding,
                                      recovered_rubrics)


def score(value):
    return {'status': 'scored', 'score': value, 'partial': False,
            'reason': 'Checked', 'evidence': [], 'eligible': True}


def test_rubric_recovery_freezes_first_valid_zero_instead_of_selecting_later_one():
    first = {'id': 'r1', 'dimension': 'analysis', **score(0)}
    later = {'id': 'r1', 'dimension': 'analysis', **score(1)}
    evaluation = {'history': [{'name': 'rubrics', 'previous': {'items': [first]}}],
                  'rubrics': {'items': [later, {'id': 'r2', 'status': 'missing'}]}}
    recovered = recovered_rubrics(evaluation)
    assert recovered['r1']['score'] == 0
    assert recovered['r2']['status'] == 'missing'


def test_grounding_recovery_rejects_reused_ids_for_different_statements_or_citations():
    fact = {'fact_id': 'F1', 'statement': 'A is 10.', 'citations': ['S1']}
    stale = {**fact, 'statement': 'A is 20.', 'faithfulness': score(1), 'citation_support': score(1)}
    wrong_citation = {**fact, 'citations': ['S2'], 'faithfulness': score(1), 'citation_support': score(1)}
    evaluation = {'history': [{'name': 'grounding', 'previous': {'facts': [stale]}}],
                  'grounding': {'facts': [wrong_citation]}}
    recovered, _ = recovered_grounding(evaluation, [fact], [])
    assert recovered['F1']['faithfulness']['status'] == 'missing'
    assert recovered['F1']['citation_support']['status'] == 'missing'


def test_full_compression_evaluation_requires_every_metric_and_valid_extraction():
    evaluation = {'rubrics': {'summary': {'overall': {'scoring_coverage': 1}}},
                  'facts': {'status': 'ok', 'facts': [{'fact_id': 'F1'}]},
                  'grounding': {'summary': {k: {'scoring_coverage': 1, 'eligible': 1}
                                            for k in ['faithfulness', 'citation_support', 'key_fact_coverage']}}}
    assert compression_complete(evaluation)
    evaluation['grounding']['summary']['key_fact_coverage']['scoring_coverage'] = .5
    assert not compression_complete(evaluation)
    evaluation['grounding']['summary']['key_fact_coverage']['scoring_coverage'] = 1
    evaluation['facts']['status'] = 'invalid'
    assert not compression_complete(evaluation)
