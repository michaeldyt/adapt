"""Score the original 600k primary panel IF its owner supplies per-cell counts (not included)."""
import argparse
import csv
import statistics
from pathlib import Path


METHODS = ('uniform', 'plr', 'plr-sharp', 'weak-region', 'weak-region-4d')
SEEDS = (701, 702, 703)


def score(path, primary_ids):
    cases = set(primary_ids)
    if len(cases) != 8:
        raise ValueError('supply the eight distinct case IDs from the locked four-factor primary panel')
    cells = {}
    with path.open(newline='', encoding='utf-8-sig') as data:
        rows = csv.DictReader(data)
        fields = {'method', 'seed', 'case_id', 'success', 'episodes'}
        if not fields <= set(rows.fieldnames or ()):
            raise ValueError(f'expected CSV columns: {sorted(fields)}')
        for r in rows:
            if r['case_id'] not in cases:
                continue
            key = (r['method'], int(r['seed']), r['case_id'])
            success, episodes = int(r['success']), int(r['episodes'])
            if key in cells or not 0 <= success <= episodes or episodes == 0:
                raise ValueError(f'{key}: duplicate or invalid counts')
            cells[key] = 100 * success / episodes
    expected = {(m, s, c) for m in METHODS for s in SEEDS for c in cases}
    if set(cells) != expected:
        raise ValueError(f'incomplete or incorrect four-factor cohort: missing {len(expected - cells.keys())}, '
                         f'extra {len(cells.keys() - expected)}')
    scores = {(m, s): statistics.mean(cells[m, s, c] for c in primary_ids) for m in METHODS for s in SEEDS}
    print('Four-factor primary (8 equally weighted cases; seed order 701, 702, 703):')
    for m in METHODS:
        values = [scores[m, s] for s in SEEDS]
        print(m, ' '.join(f'{v:.3f}' for v in values), f'{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}', sep='\t')
    gains = [scores['weak-region-4d', s] - scores['uniform', s] for s in SEEDS]
    print('Weak-region-4D minus Uniform, pp:', ', '.join(f'{v:+.3f}' for v in gains), f'; mean {statistics.mean(gains):+.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cells', type=Path, help='normalized original four-factor per-cell outcomes (see docs/stage1.md)')
    parser.add_argument('case_id', nargs=8, help='the eight primary IDs from the original locked four-factor plan')
    args = parser.parse_args()
    score(args.cells, args.case_id)
