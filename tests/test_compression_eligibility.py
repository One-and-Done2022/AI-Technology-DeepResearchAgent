import pytest
from scripts.finalize_compression_eligibility import validate_partition


def test_partition_preserves_every_fact_and_rejects_duplicate_or_missing_ids():
    facts = [{'fact_id': 'F1'}, {'fact_id': 'F2'}]
    value = {'external_fact_ids': ['F1'], 'report_metadata': [{'fact_id': 'F2', 'reason': 'Corpus scope'}]}
    assert validate_partition(value, facts) == value['report_metadata']
    for invalid in (
        {'external_fact_ids': ['F1'], 'report_metadata': []},
        {'external_fact_ids': ['F1', 'F2'], 'report_metadata': value['report_metadata']},
        {'external_fact_ids': ['F1'], 'report_metadata': [{'fact_id': 'F2', 'reason': ''}]},
    ):
        with pytest.raises(ValueError):
            validate_partition(invalid, facts)
