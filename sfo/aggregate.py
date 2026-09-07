"""Aggregate completed seeds only, refusing mixed tasks or duplicate seeds."""

import argparse
import json
from pathlib import Path
from .metrics import confidence_interval


def aggregate(paths, metric='test', expected_seeds=10):
    results = [json.loads(Path(p).read_text()) for p in paths]
    if len(results) != expected_seeds:
        raise ValueError(f"Expected {expected_seeds} completed seeds, found {len(results)}")
    if len({r['seed'] for r in results}) != len(results):
        raise ValueError("Duplicate seeds")
    if len({r['signature'] for r in results}) != 1:
        raise ValueError("Different model/data/protocol signatures; do not average incomparable runs")
    if any(r['status'] != 'completed' or r.get(metric) is None for r in results):
        raise ValueError(f"Incomplete run or unavailable metric {metric}")
    summary = confidence_interval([r[metric]['relative_l2_percent'] for r in results])
    return dict(summary, metric=metric, units='percent', name=results[0]['name'], variant=results[0]['variant'],
                seed_ids=sorted(r['seed'] for r in results),
                note='95% CI measures training-seed variation, not dataset uncertainty. Diffusion-sorption display x10 is a separate paper formatting step.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',nargs='+')
    p.add_argument('--metric',choices=['test','best_validation','last_validation'],default='test')
    p.add_argument('--expected-seeds',type=int,default=10)
    a=p.parse_args()
    print(json.dumps(aggregate(a.results,a.metric,a.expected_seeds),indent=2))


if __name__=='__main__':
    main()
