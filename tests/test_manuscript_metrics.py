import pandas as pd
import pytest

from run_suite import commands
from run_experiment import prediction_frame
from scripts.top_decile_precision import top_decile


def test_matrix_has_one_job_per_variant_seed_and_fold():
    jobs = list(commands('all', ['AB645', 'S1131', 'AB1101'], 'work', 'backbone', 'config', [42, 43, 44]))
    assert len(jobs) == len({j[-1] for j in jobs}) == 636


def test_top_decile_ties_direction_and_complex_weighting():
    # Eleven cases select two rank positions. A tie admits a third candidate.
    first = pd.DataFrame({'record_id': range(11), 'canonical_complex': 'a',
                          'y_pred': [0, 1, 1, *range(2, 10)], 'y_true': [-1, -2, 0, *([1]*8)]})
    second = pd.DataFrame({'record_id': range(11, 21), 'canonical_complex': 'b',
                           'y_pred': range(10), 'y_true': [0] + [-1]*9})
    small = second.iloc[:2].assign(record_id=[21,22], canonical_complex='small')
    frame = pd.concat([first, second, small], ignore_index=True)
    data = pd.concat([frame.assign(seed=42), frame.assign(seed=43)], ignore_index=True)
    details, result = top_decile(data)
    assert result['eligible_complexes'] == 2 and result['n_seeds'] == 2
    assert result['precision_percent'] == pytest.approx(100 / 3)
    assert details[details.canonical_complex == 'a'].n_selected.eq(3).all()
    with pytest.raises(ValueError, match='same variants'):
        top_decile(data.iloc[:-1])


def test_screening_reads_native_trainer_predictions():
    rows = [dict(source_index=i, pdb_id='abcd', mutation='test', target_raw=i-1, pred_raw=i)
            for i in range(10)]
    folds = [prediction_frame(rows[:5], 1, seed=42), prediction_frame(rows[5:], 2, seed=42)]
    detail, result = top_decile(pd.concat(folds))
    assert detail.canonical_complex.tolist() == ['ABCD']
    assert result['precision_percent'] == 100


def test_shared_candidates_are_applied_before_complex_eligibility():
    one_seed = pd.DataFrame({'record_id': range(20), 'canonical_complex': ['a']*10 + ['b']*10,
                             'y_true': [-1]*10 + [0]*10, 'y_pred': list(range(10))*2})
    frame = pd.concat([one_seed.assign(seed=42), one_seed.assign(seed=43)])
    shared = range(1, 20)
    _, full = top_decile(frame)
    details, matched = top_decile(frame, candidate_ids=shared)
    assert full['precision_percent'] == 50 and matched['precision_percent'] == 0
    assert details.canonical_complex.tolist() == ['b','b']
    with pytest.raises(ValueError, match='missing requested'):
        top_decile(frame, candidate_ids=[999])
    with pytest.raises(ValueError, match='same variants'):
        top_decile(frame[(frame.seed == 42) | (frame.record_id == 0)], candidate_ids=shared)
