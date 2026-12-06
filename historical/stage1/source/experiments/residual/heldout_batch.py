import argparse
import csv
import json
import msvcrt
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / 'runs'
BATCH = RUNS / 'heldout-batch-v1'
TERRAIN = 'WalkerFrictionStandard'
SEEDS = (456, 457, 458)
METHODS = ('uniform', 'plr', 'group-plr', 'mix-plr')
FIELDS = ('slope_degrees', 'ground_static_friction', 'damper_scale', 'left_arm_mass_scale',
          'right_arm_mass_scale', 'left_leg_mass_scale', 'right_leg_mass_scale')


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    destination = BATCH / name
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    for attempt in range(8):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.1 * (attempt + 1))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def models():
    result = {}
    for index in ('formal-runs-verified.json', 'group-runs-verified.json'):
        for entry in read(HERE / index):
            key = (entry.get('sampler', 'group-plr'), entry['seed'])
            source = entry['run_id']
            meta = read(RUNS / source / 'run.json')
            require(meta['sampler'] == key[0] and meta['seed'] == key[1] and meta['steps'] == 100000 and meta['device'] == 'cpu' and (ROOT / 'results' / source / 'Walker/checkpoint.pt').is_file(), source)
            result[key] = entry
    require(set(result) == {(method, seed) for method in METHODS[:3] for seed in SEEDS}, 'Incomplete formal indexes')
    return result


def launch(key, args, state):
    source = state.get(key)
    if source and (RUNS / source / 'summary.json').exists():
        return source
    command = [sys.executable, str(HERE / 'run.py'), *map(str, args)]
    print(key, flush=True)
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as worker:
        for line in worker.stdout:
            if line.startswith('Output directory: '):
                source = Path(line.partition(': ')[2].strip()).name
                state[key] = source
                save('attempts.json', state)
        if worker.wait():
            raise RuntimeError(f'{key} failed; inspect {source}')
    require(source and (RUNS / source / 'summary.json').exists(), key)
    return source


def evaluate(key, source, seed, case, state, levels):
    mode = 'evaluate' if source else 'frozen'
    model_args = ['--from-run', source, '--alpha', '0.2'] if source else []
    case_args = [] if case is None else ['--test-case', case]
    run = launch(key, [mode, TERRAIN, '--dynamics-context', '--seed', seed, '--episodes', 100, *model_args, *case_args], state)
    folder = RUNS / run
    meta = read(folder / 'run.json')
    require((meta['from_run'], meta['seed'], meta['test_case'], meta['mode']) == (source, seed, case, mode) and meta['terrain'] == TERRAIN and meta['dynamics_context'] and not meta['joint_pool'] and meta['device'] == 'cpu' and meta['alpha'] == (.2 if source else 0), key)
    require('--deterministic' in read(folder / 'commands.json')['trainer'], key)
    with (folder / 'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    require(sorted(Counter(row['agent'] for row in rows).values()) == [10]*10 and len({(row['agent'], row['episode']) for row in rows}) == 100, key)
    expected = [0, .6, 1, 1, 1, 1, 1] if case is None else levels[case]['values']
    for row in rows:
        require(all(abs(float(row[col]) - value) < .00011 for col, value in zip(FIELDS, expected)) and abs(float(row['ground_dynamic_friction']) - expected[1]) < .00011 and row['friction_combine'] == 'Average' and abs(float(row['body_friction']) - .6) < .00011, key)
    counts = Counter(row['outcome'] for row in rows)
    summary = read(folder / 'summary.json')
    require(all(counts[outcome] == summary[outcome] for outcome in ('success', 'fall', 'timeout')) and sum(summary[outcome] for outcome in ('success', 'fall', 'timeout')) == 100, key)
    return dict(run_id=run, source=source, seed=seed, case=case, values=expected, **{outcome:counts[outcome] for outcome in ('success', 'fall', 'timeout')})


def experiment(index):
    cells = [(method, seed, case) for method in METHODS for seed in SEEDS for case in range(16)]
    cells.extend(('frozen', 456, case) for case in range(16))
    save('plan.json', dict(models=list(index.values()), heldout=cells, mix_source=list(SEEDS)))
    state = read(BATCH / 'attempts.json') if (BATCH / 'attempts.json').exists() else {}
    levels = read(HERE / 'joint-heldout-v1.json')['levels']
    for seed in SEEDS:
        key = f'mix-plr/{seed}/train'
        source = launch(key, ['train', TERRAIN, '--dynamics-context', '--method', 'residual', '--seed', seed, '--steps', 100000, '--alpha', .2, '--joint-pool', '--sampler', 'mix-plr'], state)
        folder = RUNS / source
        meta = read(folder / 'run.json')
        require(meta['seed'] == seed and meta['steps'] == 100000 and meta['sampler'] == 'mix-plr' and meta['joint_pool'] and not meta['from_run'] and not meta['resume_from'], key)
        steps = max(map(int, re.findall(r'Walker-(\d+)\.onnx', (folder / 'python.log').read_text(errors='replace'))))
        require(100000 <= steps < 101000, key)
        with (folder / 'batch-model-check.log').open('w') as log:
            subprocess.run([sys.executable, str(HERE / 'check_local.py'), '--dynamics-context', '--run', source], cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
        index['mix-plr', seed] = dict(run_id=source, actual_steps=steps, seed=seed, sampler='mix-plr')
    save('models.json', list(index.values()))
    verified = BATCH / 'verified-cells.json'
    results = read(verified) if verified.exists() else {}
    for name in ('source-eval-results.json', 'group-source-evals.json'):
        for entry in read(HERE / name):
            state['{}/{}/source'.format(entry['sampler'], entry['seed'])] = entry['run_id']
    for method, seed, case in [(method, seed, None) for method in METHODS for seed in SEEDS] + cells:
        key = f'{method}/{seed}/' + ('source' if case is None else str(case))
        model = index.get((method, seed))
        validated = evaluate(key, model['run_id'] if model else None, seed, case, state, levels)
        if results.get(key) != validated:
            results[key] = validated
            save('verified-cells.json', results)
    per_model = {}
    for method, seed in list(index) + [('frozen', 456)]:
        rates = [results[f'{method}/{seed}/{case}']['success'] for case in range(16)]
        per_model[f'{method}/{seed}'] = dict(mean_pct=statistics.mean(rates), worst_four_pct=statistics.mean(sorted(rates)[:4]))
    means = {method:[per_model[f'{method}/{seed}']['mean_pct'] for seed in SEEDS] for method in METHODS}
    pairs = {f'{left} minus {right}':[a-b for a,b in zip(means[left], means[right])] for pos,left in enumerate(METHODS) for right in METHODS[:pos]}
    save('statistics.json', dict(per_model=per_model, methods={method:dict(mean_pct=statistics.mean(values), sample_sd_pp=statistics.stdev(values)) for method,values in means.items()}, paired_differences_pp=pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--notify', action='store_true')
    args = parser.parse_args()
    index = models()
    if args.execute:
        BATCH.mkdir(exist_ok=True)
        try:
            with (BATCH / 'batch.lock').open('a+b') as lock:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                experiment(index)
            message = 'Walker: all 208 held-out evaluations are complete. Results: statistics.json.'
        except Exception as error:
            message = f'Walker evaluation stopped: {error}. See the batch log.'
            raise
        finally:
            if args.notify and 'message' in locals():
                import ctypes
                ctypes.windll.user32.MessageBoxW(None, message, 'ADAPT-Walker', 0x00010040)
    else:
        print('9 indexed models; 3 fresh mix runs; 208 held-out cells; 3 new source cells.')
