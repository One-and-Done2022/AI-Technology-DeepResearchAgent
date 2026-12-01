from scripts.repair_compression_evidence import reference_payload, expand_references
from evaluation.research_judge import _assessment, _validate_quotes


def test_markdown_table_and_long_lines_have_exact_substring_references():
    report = '**实体：** 数值 10。\n| A | 2 |\n' + '长文本' * 500
    payload, refs, _ = reference_payload({'report': report})
    assert ''.join(row['text'] for row in payload['report']) == report
    raw = {'items': [{'evidence': list(refs)}]}
    expanded = expand_references(raw, refs, {})
    assessment = _assessment({'score': 1, 'partial': False, 'reason': 'Supported',
                               'evidence': expanded['items'][0]['evidence']}, {0, 1})
    assert _validate_quotes(assessment, {'report': report}, report=True)['status'] == 'scored'


def test_source_references_cannot_cross_source_boundaries():
    payload, report_refs, source_refs = reference_payload({
        'report': 'Report', 'sources': [{'source_id': 'S1', 'text': 'Evidence A'},
                                        {'source_id': 'S2', 'text': 'Evidence B'}]})
    ref = next(iter(source_refs['S2']))
    raw = {'facts': [{'faithfulness': {'evidence': [{'source_id': 'S1', 'quote': ref}]}}]}
    expanded = expand_references(raw, report_refs, source_refs)
    assert expanded['facts'][0]['faithfulness']['evidence'][0]['quote'] == ref
    assert raw['facts'][0]['faithfulness']['evidence'][0]['quote'] == ref


def test_reference_expansion_preserves_scores_and_unrecognized_refs():
    raw = {'items': [{'id': 'r1', 'score': 0, 'partial': False,
                       'evidence': ['R00001', 'NONEXISTENT']}]}
    expanded = expand_references(raw, {'R00001': '**Original**'}, {})
    assert expanded['items'][0]['score'] == 0
    assert expanded['items'][0]['evidence'] == ['**Original**', 'NONEXISTENT']


def test_reference_objects_resolve_using_original_text_instead_of_generated_text():
    raw = {'items': [{'evidence': [{'ref': 'R1', 'text': 'Invented'}]}],
           'facts': [{'faithfulness': {'evidence': [{'source_id': 'S1',
                                                     'quote': {'ref': 'E1', 'text': 'Invented'}}]}}]}
    expanded = expand_references(raw, {'R1': '**Exact report**'}, {'S1': {'E1': 'Exact source'}})
    assert expanded['items'][0]['evidence'] == ['**Exact report**']
    assert expanded['facts'][0]['faithfulness']['evidence'][0]['quote'] == 'Exact source'
