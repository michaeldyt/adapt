"""Regenerate the 300k sampler table and its video case from locked cell outcomes."""
import argparse
import csv
import hashlib
import io
import json
import statistics as stats
import zipfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path


DATA = Path(__file__).resolve().parent / 'two-factor'
LOCKED = {
    'cells.json': '0e45ef9770a977b39f5adcb63e98f7a9b9620c69e5fab5fe0c3ba19fe42030f2',
    'models.json': '4154cc5e6be55a5a91f3be962616105a5cf521ab5284edb63899a824f1740aea',
    'plan.json': 'f5e86ac10e5eb45b24caaace7baf27b1b17392a8276f993467e6609d8e357dec',
}
GROUPS = ('id', 'slope_only', 'friction_only', 'moderate_compound', 'far_compound', 'all_ood')
OUTCOMES = ('success', 'fall', 'timeout')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    data = (DATA / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == LOCKED[name], f'{name}: original ledger hash differs')
    return json.loads(data)


def episode_counts(archive, key, values):
    """Use the original formal_300k.export delivery layout; never extract or load a model."""
    with archive.open(f'evaluation/{key}/episodes.csv') as data:
        rows = list(csv.DictReader(io.TextIOWrapper(data, encoding='utf-8-sig', newline='')))
    require(sorted(Counter(r['agent'] for r in rows).values()) == [10] * 10 and
            len({(r['agent'], r['episode']) for r in rows}) == 100, f'{key}: incomplete Walker quotas')
    fields = ('slope_degrees', 'ground_static_friction', 'damper_scale', 'left_arm_mass_scale',
              'right_arm_mass_scale', 'left_leg_mass_scale', 'right_leg_mass_scale')
    for r in rows:
        require(all(abs(float(r[f]) - v) < 0.00011 for f, v in zip(fields, values)) and
                abs(float(r['ground_dynamic_friction']) - values[1]) < 0.00011 and
                r['friction_combine'] == 'Average', f'{key}: applied physics do not match the plan')
    counts = Counter(r['outcome'] for r in rows)
    require(not counts.keys() - set(OUTCOMES), f'{key}: unexpected outcome')
    return {k: counts[k] for k in OUTCOMES}


def replay(archive):
    plan, models, cells = (load(f'{name}.json') for name in ('plan', 'models', 'cells'))
    methods, seeds, cases = plan['methods'], plan['seeds'], plan['cases']
    quota = plan['episodes_per_cell']
    require((methods, seeds, quota, plan['steps'], plan['primary']) ==
            (['uniform', 'plr', 'plr-sharp', 'weak-region'], [701, 702, 703], 100, 300000,
             'moderate_compound'), 'unexpected study design')
    require(hashlib.sha256((DATA / 'WalkerTerrainBandV1.json').read_bytes()).hexdigest() ==
            plan['training_pool_sha256'], 'training-pool hash mismatch')
    require(Counter(c['group'] for c in cases) == dict(zip(GROUPS[:-1], (2, 4, 4, 4, 4))) and
            len({c['id'] for c in cases}) == 18, 'incomplete held-out design')
    model_keys = {f'{method}/{seed}' for method in methods for seed in seeds}
    require(set(models) == model_keys and set(cells) == {f"{k}/{c['id']}" for k in model_keys for c in cases},
            'model or cell cohort differs from the complete plan')
    video_id, = [c['id'] for c in cases if c['values'][:2] == [9.382933, 0.139822]]
    scores, video = {}, {}
    for method in methods:
        for seed in seeds:
            model_key = f'{method}/{seed}'
            model = models[model_key]
            if archive is not None:
                ck = archive.read(f"models/{model_key}/Walker-{model['step']}.pt")
                require(hashlib.sha256(ck).hexdigest() == model['sha256'], f'{model_key}: checkpoint differs')
            groups = defaultdict(list)
            for case in cases:
                key = f"{model_key}/{case['id']}"
                cell = cells[key]
                require((cell['source'], cell['step'], cell['seed'], cell['values']) ==
                        (model['source'], model['step'], seed, case['values']), f'{key}: provenance mismatch')
                counts = {k: cell[k] for k in OUTCOMES}
                require(all(type(n) is int and n >= 0 for n in counts.values()) and sum(counts.values()) == quota,
                        f'{key}: invalid counts')
                if archive is not None:
                    counted = episode_counts(archive, key, case['values'])
                    require(counted == counts, f'{key}: delivered episodes contradict cell record')
                    counts = counted
                pct = 100 * counts['success'] / quota
                groups[case['group']].append(pct)
                if case['group'] != 'id':
                    groups['all_ood'].append(pct)
                if case['id'] == video_id:
                    video[method, seed] = counts['success']
            scores[method, seed] = {g: stats.mean(groups[g]) for g in GROUPS}

    print(f'Two-factor: {len(models)} policies, {len(cells)} cells, {len(cells) * quota} episodes.')
    print('\t'.join(('sampler', *GROUPS)))
    for method in methods:
        row = []
        for g in GROUPS:
            v = [scores[method, seed][g] for seed in seeds]
            row.append(f'{stats.mean(v):.2f} ± {stats.stdev(v):.2f}')
        print('\t'.join([method, *row]))
    primary = plan['primary']
    best = max((m for m in methods if m != 'weak-region'),
               key=lambda m: stats.mean(scores[m, s][primary] for s in seeds))
    gains = [scores['weak-region', s][primary] - scores[best, s][primary] for s in seeds]
    print(f'Weak-region minus {best} (primary, pp):', ', '.join(f'{v:+.2f}' for v in gains),
          f'; mean {stats.mean(gains):+.2f}; +{plan["target_pp"]} pp target met: {stats.mean(gains) >= plan["target_pp"]}')
    print(f'Video case {video_id}: successes out of {quota}, seeds {seeds}')
    for m in ('plr-sharp', 'weak-region'):
        counts = [video[m, s] for s in seeds]
        print(f'{m}: {counts}; {100 * stats.mean(counts) / quota:.1f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery', type=Path, help='optional original two-factor delivery.zip: count the CSVs and check model hashes')
    args = parser.parse_args()
    with (zipfile.ZipFile(args.delivery) if args.delivery else nullcontext()) as archive:
        replay(archive)
