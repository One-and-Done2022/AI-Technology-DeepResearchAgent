from scripts.summarize_drb2_partial_rubrics import aggregate, counts, select_assessments


def row(score):
    return {'id': 'analysis:1', 'dimension': 'analysis', 'text': 'Explain A.',
            'score': score, 'partial': False, 'reason': 'Checked',
            'evidence': ['A works.'] if score == 1 else [], 'status': 'scored'}


def test_missing_scores_are_not_zero_but_full_denominator_bounds_include_them():
    first = counts([row(1), {'status': 'missing'}])
    empty = counts([{'status': 'missing'}])
    result = aggregate([first, empty])
    assert result['macro_rate'] == 1
    assert result['questions_scored'] == 1
    assert result['coverage'] == 1 / 3
    assert result['macro_full_denominator_lower'] == .25
    assert result['macro_full_denominator_upper'] == 1


def test_history_uses_first_valid_not_favorable_and_preserves_current_view():
    case = {'rubric': {'analysis': ['Explain A.']}}
    record = {'report': {'content': 'A works.'}, 'evaluation': {
        'history': [{'name': 'rubrics', 'previous': {'items': [row(0)]}}],
        'rubrics': {'items': [row(1)]}}}
    latest, _ = select_assessments(record, case)
    recovered, conflicts = select_assessments(record, case, True)
    assert latest['analysis:1']['score'] == 1
    assert recovered['analysis:1']['score'] == 0
    assert conflicts == [{'id': 'analysis:1', 'scores': [0, 1], 'selected': 0}]


def test_scored_record_with_nonexact_quote_is_rejected():
    case = {'rubric': {'analysis': ['Explain A.']}}
    record = {'report': {'content': 'Different text.'}, 'evaluation': {'rubrics': {'items': [row(1)]}}}
    selected, _ = select_assessments(record, case)
    assert selected['analysis:1']['status'] == 'invalid'
    assert selected['analysis:1']['score'] is None
