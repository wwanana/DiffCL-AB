"""Evaluate Table 6's retrospective screening metric on a supplied prediction set."""

import argparse
import json
from math import ceil

import numpy as np
import pandas as pd


def top_decile(frame, *, candidate_ids=None):
    fields = ['seed', 'record_id', 'canonical_complex', 'y_true', 'y_pred']
    missing = set(fields) - set(frame)
    if missing:
        raise ValueError(f'Missing prediction columns: {sorted(missing)}')
    for field in ('dataset', 'protocol', 'method', 'model', 'variant'):
        if field in frame and frame[field].nunique(dropna=False) != 1:
            raise ValueError(f'Choose a single {field} before evaluation')
    data = frame[fields].copy()
    n_seeds = data.seed.nunique()
    if candidate_ids is not None:
        candidates = pd.Index(candidate_ids)
        if candidates.empty or candidates.hasnans or not candidates.is_unique:
            raise ValueError('The shared candidate list must contain unique, nonmissing record IDs')
        if not candidates.isin(data.record_id).all():
            raise ValueError('Predictions are missing requested candidate IDs')
        data = data.loc[data.record_id.isin(candidates)].copy()
    if data.empty or data.isna().any().any() or data.duplicated(['seed', 'record_id']).any():
        raise ValueError('Supply one complete row per record and seed')
    for col in ('y_true', 'y_pred'):
        data[col] = pd.to_numeric(data[col], errors='raise')
        if not np.isfinite(data[col]).all():
            raise ValueError(f'Non-finite {col}')
    records = data.groupby('record_id')
    if not records.size().eq(n_seeds).all() or (records[['canonical_complex', 'y_true']].nunique() != 1).any().any():
        raise ValueError('Seeds must evaluate the same variants, labels and complexes')
    scores = []
    for (seed, complex_id), group in data.groupby(['seed', 'canonical_complex']):
        if len(group) < 10:
            continue
        k = ceil(len(group) / 10)
        cutoff = group.y_pred.nsmallest(k).iloc[-1]
        selected = group[group.y_pred <= cutoff]
        scores.append((seed, complex_id, len(group), len(selected),
                       (selected.y_true < 0).mean(), (group.y_true < 0).mean()))
    if not scores:
        raise ValueError('No complex has ten or more measured candidates')
    details = pd.DataFrame(scores, columns=['seed', 'canonical_complex', 'n_candidates',
                                            'n_selected', 'precision', 'prevalence'])
    means = details.groupby('seed')[['precision', 'prevalence']].mean().mean()
    return details, {'n_seeds': int(n_seeds), 'eligible_complexes': int(details.canonical_complex.nunique()),
                     'precision_percent': 100 * means.precision, 'mean_prevalence_percent': 100 * means.prevalence}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', nargs='+', help='Prediction CSVs for one dataset, protocol and model')
    parser.add_argument('--candidate-ids', help='CSV with a record_id column defining the shared test candidates')
    parser.add_argument('--by-complex', help='Optional output CSV with one row per seed and complex')
    args = parser.parse_args()
    frames = [pd.read_csv(path, float_precision='round_trip') for path in args.predictions]
    candidates = pd.read_csv(args.candidate_ids, usecols=['record_id'])['record_id'] if args.candidate_ids else None
    details, summary = top_decile(pd.concat(frames, ignore_index=True), candidate_ids=candidates)
    if args.by_complex:
        details.to_csv(args.by_complex, index=False)
    print(json.dumps(summary, indent=2))
