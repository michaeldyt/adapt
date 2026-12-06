import argparse
import csv
import ctypes
import hashlib
import msvcrt
import random
import statistics
from collections import Counter

import heldout_batch as batch


OLD = batch.BATCH
batch.BATCH = batch.RUNS / 'budget-probe-v1'
BOUNDS = [(-5, 5), (.15, .60), (1, 1.8)] + [(.75, 1.25)] * 4
STAGES = (50000, 100000, 200000, 300000)


def plan():
    paths = batch.read(batch.HERE / 'joint-pools-manifest.json')
    for name, digest in paths.items():
        batch.require(hashlib.sha256((batch.ROOT / name).read_bytes()).hexdigest() == digest, name)
    levels = batch.read(next(batch.ROOT / name for name in paths if 'WalkerJointTrain' in name))['levels']
    forbidden = {tuple(item['values']) for item in levels + batch.read(batch.HERE / 'joint-heldout-v1.json')['levels']}
    ordered = sorted(levels, key=lambda item: item['values'][2])
    rng = random.Random(462103)
    anchors = [rng.choice(ordered[start:start + 8]) for start in range(0, 64, 8)]
    pairs = []
    for anchor in anchors:
        neighbor = []
        for value, (lower, upper) in zip(anchor['values'], BOUNDS):
            delta = rng.choice((-1, 1)) * .02 * (upper - lower)
            target = value + delta if lower <= value + delta <= upper else value - delta
            neighbor.append(round(target, 8))
        batch.require(tuple(neighbor) not in forbidden, 'Duplicate neighbor')
        forbidden.add(tuple(neighbor))
        pairs.append(dict(level=anchor['id'], seen=anchor['values'], near=neighbor))
    return dict(seed=462103, pairs=pairs, stages=STAGES, training_seed=456,
                existing=batch.read(OLD / 'models.json'), budgets=[100000, 300000], pool_hashes=paths)


def cell(key, source, seed, step, values, state):
    mode = 'evaluate' if source else 'frozen'
    args = [mode, batch.TERRAIN, '--seed', seed, '--episodes', 100, '--dynamics-context',
            '--slope', values[0], '--friction', values[1], '--damper-scale', values[2], '--mass-scale', *values[3:]]
    if source:
        args.extend(['--from-run', source, '--alpha', .2])
    if step:
        args.extend(['--from-step', step])
    run = batch.launch(key, args, state)
    folder = batch.RUNS / run
    meta = batch.read(folder / 'run.json')
    batch.require((meta['mode'], meta['from_run'], meta['from_step'], meta['seed']) == (mode, source, step, seed), key)
    batch.require('--deterministic' in batch.read(folder / 'commands.json')['trainer'] and meta['dynamics_context'] and not meta['joint_pool'], key)
    if source:
        target = f'Walker-{step}.pt' if step else 'checkpoint.pt'
        log = (folder / 'python.log').read_text(errors='replace')
        batch.require(any('Initializing from' in line and source in line and target in line for line in log.splitlines()), key + ' checkpoint not loaded')
        batch.require('Failed to load for module' not in log and 'Did not find these keys' not in log, key)
    with (folder / 'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    batch.require(sorted(Counter(row['agent'] for row in rows).values()) == [10]*10 and len({(row['agent'], row['episode']) for row in rows}) == 100, key)
    for row in rows:
        batch.require(all(abs(float(row[field])-value) < .00011 for field, value in zip(batch.FIELDS, values)) and abs(float(row['ground_dynamic_friction'])-values[1]) < .00011 and row['friction_combine'] == 'Average', key)
    counts = Counter(row['outcome'] for row in rows)
    summary = batch.read(folder / 'summary.json')
    batch.require(all(counts[outcome] == summary[outcome] for outcome in ('success','fall','timeout')) and summary['episodes'] == 100, key)
    return dict(run=run, source=source, step=step, seed=seed, values=values, success=counts['success'], fall=counts['fall'], timeout=counts['timeout'])


def run(probe):
    manifest = batch.BATCH / 'plan.json'
    if manifest.exists():
        batch.require(batch.read(manifest) == probe, 'Plan changed')
    else:
        batch.save('plan.json', probe)
    state = batch.read(batch.BATCH / 'attempts.json') if (batch.BATCH / 'attempts.json').exists() else {}
    results = batch.read(batch.BATCH / 'cells.json') if (batch.BATCH / 'cells.json').exists() else {}
    def panel(label, source, seed, step=None):
        if source:
            with (batch.RUNS / source / 'episodes.csv').open() as stream:
                visited = Counter(int(row['joint_level_id']) for row in csv.DictReader(stream))
            batch.require(all(visited[pair['level']] for pair in probe['pairs']), 'Unvisited training anchor')
        for pair in probe['pairs']:
            for side in ('seen', 'near'):
                key = f'{label}/{side}/{pair["level"]}'
                result = cell(key, source, seed, step, pair[side], state)
                if results.get(key) != result:
                    results[key] = result
                    batch.save('cells.json', results)
        rates = {side: [results[f'{label}/{side}/{pair["level"]}']['success'] for pair in probe['pairs']] for side in ('seen','near')}
        batch.save('panel-' + label + '.json', dict(rates=rates, seen_pct=statistics.mean(rates['seen']), near_pct=statistics.mean(rates['near']), near_minus_seen_pp=[near-seen for seen,near in zip(rates['seen'],rates['near'])]))

    models = {(entry.get('sampler', 'group-plr'), entry['seed']):entry['run_id'] for entry in probe['existing']}
    panel('uniform-456-original100k', models['uniform',456], 456)
    panel('frozen', None, 456)
    source = batch.launch('train-300k', ['train', batch.TERRAIN, '--dynamics-context', '--seed', 456, '--alpha', .2, '--joint-pool', '--steps', 300000, '--checkpoint-interval', 50000, '--keep-checkpoints', 10], state)
    directory = batch.ROOT / 'results' / source / 'Walker'
    steps = sorted(int(file.stem.split('-')[-1]) for file in directory.glob('Walker-*.pt'))
    for target in STAGES:
        actual = max(steps) if target == 300000 else min(steps, key=lambda value: abs(value-target))
        batch.require(abs(actual-target) < 1000 and max(steps)>=300000, 'Unexpected checkpoints')
        panel(f'uniform-456-long-{target}', source, 456, actual)
    for (method, seed), source in models.items():
        if (method,seed) != ('uniform',456):
            panel(f'{method}-{seed}-original100k', source, seed)
    batch.require(len(results) == 272, 'Incomplete probe')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--notify', action='store_true')
    args = parser.parse_args()
    probe = plan()
    probe['stages'] = list(STAGES)
    print('Training anchors:', [pair['level'] for pair in probe['pairs']], flush=True)
    if args.execute:
        batch.BATCH.mkdir(exist_ok=True)
        try:
            with (batch.BATCH / 'batch.lock').open('a+b') as lock:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                run(probe)
            message = 'Walker budget probe complete: 272 cells.'
        except Exception as error:
            message = f'Walker budget probe stopped: {error}'
            raise
        finally:
            if args.notify and 'message' in locals():
                ctypes.windll.user32.MessageBoxW(None, message, 'Walker budget probe', 0x00010040)
