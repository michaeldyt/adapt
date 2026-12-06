#!/usr/bin/env python3
"""Run once: PYTHON repro/context/run_film_study.py --film-manifest FILE --output NEW."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT / 'repro/context'))
from experiment import fresh_directory, require, runtime_fingerprint, save_json, sha256
from checkpoint_convergence import analyze

ACTIVE = set()
LOCK = threading.Lock()
STOP = threading.Event()


def kill(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def cleanup():
    STOP.set()
    with LOCK:
        processes = list(ACTIVE)
    for process in processes:
        kill(process)


def interrupted(signum, frame):
    cleanup()
    raise SystemExit(128 + signum)


def command(argv, seed, logfile):
    require(not STOP.is_set(), 'Study cancelled')
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=str(seed), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    argv = ['taskset', '-c', f'{seed * 8}-{seed * 8 + 7}', 'xvfb-run', '-a', *map(str, argv)]
    start = time.monotonic()
    with open(logfile, 'x') as log:
        with LOCK:
            require(not STOP.is_set(), 'Study cancelled')
            process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, start_new_session=True, cwd=ROOT)
            ACTIVE.add(process)
        try:
            code = process.wait(timeout=3600)
            require(code == 0, f'Command failed ({code}): {logfile}')
        except BaseException:
            cleanup()
            raise
        finally:
            kill(process)
            with LOCK:
                ACTIVE.discard(process)
    return {'command': argv, 'log': str(logfile), 'log_sha256': sha256(logfile),
            'seconds': time.monotonic() - start, 'returncode': code}


def lanes(function):
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(function, seed) for seed in range(3)]
        try:
            return [future.result() for future in as_completed(futures)]
        except BaseException:
            cleanup()
            raise


def main():
    import torch
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--film-manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    protocol_path = ROOT / 'repro/context/film_convergence_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    manifest_path = Path(args.film_manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    runs = manifest['runs']
    require(len(runs) == 3 and {r['train_seed'] for r in runs} == {0, 1, 2}
            and all(r['method'] == 'film' and r['additional_steps'] == 2000000 for r in runs),
            'Expected exactly three fresh 2M FiLM runs')
    require(sha256(manifest['initial_checkpoint']) == manifest['initial_sha256'], 'Initialization changed')
    configs = [yaml.safe_load(Path(r['config']).read_text()) for r in runs]
    envs = {c['env_settings']['env_path'] for c in configs}
    require(len(envs) == 1, 'Training runtime mismatch')
    executable = next(iter(envs))
    prior_runtime_path = ROOT / 'results/context-integrated-v1-study/runtime_fingerprint_v2.json'
    prior_runtime = json.loads(prior_runtime_path.read_text())
    current_runtime = runtime_fingerprint(executable)
    require(current_runtime == prior_runtime, 'Learned/current runtime mismatch')
    learned_migration_path = ROOT / 'results/context-learned-init/migration.json'
    film_migration_path = Path(manifest['initial_checkpoint']).parent / 'migration.json'
    learned_migration = json.loads(learned_migration_path.read_text())
    film_migration = json.loads(film_migration_path.read_text())
    require(learned_migration['source_sha256'] == film_migration['source_sha256']
            == '36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128',
            'Initialization foundations differ')
    paired_configuration = []
    template = yaml.safe_load((ROOT / 'config/ppo/WalkerContext.yaml').read_text())
    for run, config in zip(runs, configs):
        trainer = config['behaviors']['Walker']
        prior_path = ROOT / ('results/context-integrated-v1-learned-configs/'
                            f'context-integrated-v1-learned-s{run["train_seed"]}.yaml')
        prior = yaml.safe_load(prior_path.read_text())
        matched_fields = ('hyperparameters', 'reward_signals', 'network_settings',
                          'max_steps', 'time_horizon', 'summary_freq')
        for field in matched_fields:
            require(trainer[field] == prior['behaviors']['Walker'][field],
                    f'Learned/FiLM mismatch: {field}')
        for field in ('environment_parameters', 'engine_settings'):
            require(config[field] == prior[field], f'Learned/FiLM mismatch: {field}')
        paired_configuration.append({'seed': run['train_seed'], 'learned_config': str(prior_path),
                                     'learned_sha256': sha256(prior_path),
                                     'film_config': run['config'], 'film_sha256': sha256(run['config']),
                                     'matched_trainer_fields': list(matched_fields),
                                     'matched_config_fields': ['environment_parameters', 'engine_settings']})
        require(trainer['max_steps'] == 2000000 and trainer['checkpoint_interval'] == 100000
                and trainer['keep_checkpoints'] >= 20 and trainer['trainer_type'] == 'film_ppo', 'Invalid training schedule/retention')
        require(trainer['hyperparameters'] == template['behaviors']['Walker']['hyperparameters']
                and trainer['hyperparameters']['learning_rate_schedule'] == 'linear', 'PPO differs')
        require(config['environment_parameters'] == {
                    **template['environment_parameters'], 'context_mode': float(run['context_mode']),
                    'terrain_seed': float(run['train_seed'])}, 'Domain randomization differs')
        require(config['torch_settings']['device'] in ('cuda', 'cuda:0'),
                'Use --device cuda:0: each lane exposes only its own physical GPU')
        require(Path(trainer['init_path']).resolve() == Path(manifest['initial_checkpoint']).resolve(), 'Initialization mismatch')
        require(not Path(run['checkpoint']).parent.parent.exists(), 'Existing training output; refusing overwrite')
        require('--force' not in run['command'] and '--resume' not in run['command'], 'No force/resume allowed')
    output = fresh_directory(args.output)
    logs = output / 'logs'
    logs.mkdir()
    sources = sorted((ROOT / 'repro/context').glob('*.py')) + [ROOT / 'config/ppo/WalkerContext.yaml', Path(__file__).resolve()]
    snapshot = {'protocol': protocol, 'protocol_sha256': sha256(protocol_path),
                'validation_cells_sha256': sha256(protocol['validation_cells']),
                'full_cells_sha256': sha256(protocol['full_cells']),
                'runtime': runtime_fingerprint(executable),
                'reuse_provenance': {'runtime_file': str(prior_runtime_path),
                    'runtime_file_sha256': sha256(prior_runtime_path),
                    'learned_migration_sha256': sha256(learned_migration_path),
                    'film_migration_sha256': sha256(film_migration_path),
                    'common_source_sha256': learned_migration['source_sha256'],
                    'paired_configuration': paired_configuration},
                'manifest': manifest, 'manifest_sha256': sha256(manifest_path),
                'initial_sha256': manifest['initial_sha256'],
                'source_sha256': {str(p): sha256(p) for p in sources},
                'config_sha256': {r['config']: sha256(r['config']) for r in runs}}
    save_json(output / 'pretraining_snapshot.json', snapshot)
    records = []
    record_lock = threading.Lock()

    def execute(argv, seed, label):
        result = command(argv, seed, logs / f'{label}.log')
        with record_lock:
            records.append(result)
        return result

    def train(seed):
        run = next(r for r in runs if r['train_seed'] == seed)
        return execute(run['command'], seed, f'train-film-s{seed}')

    lanes(train)
    require(runtime_fingerprint(executable) == snapshot['runtime'], 'Runtime changed during training')
    require(all(sha256(p) == digest for p, digest in snapshot['source_sha256'].items()), 'Sources changed during training')
    selection = []
    for method in protocol['methods']:
        for seed in range(3):
            directory = (Path(next(r for r in runs if r['train_seed'] == seed)['checkpoint']).parent
                         if method == 'film' else ROOT / f'results/context-integrated-v1-learned-s{seed}/Walker')
            saved = []
            for path in sorted(directory.glob('Walker-*.pt')):
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                step = int(checkpoint['global_step']['_GlobalSteps__global_step'])
                saved.append((step, path))
                del checkpoint
            for budget in protocol['budgets']:
                if budget == 2000000:
                    path = directory / 'checkpoint.pt'
                    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                    step = int(checkpoint['global_step']['_GlobalSteps__global_step'])
                    del checkpoint
                else:
                    require(bool(saved), f'No retained checkpoints: {directory}')
                    step, path = min(saved, key=lambda item: (abs(item[0] - budget), item[0], str(item[1])))
                require(abs(step - budget) <= 1000, f'No nearby checkpoint: {method}/{seed}/{budget}, got {step}')
                selection.append({'run_id': f'{method}-s{seed}-b{budget}', 'method': method,
                                  'train_seed': seed, 'budget': budget, 'actual_step': step,
                                  'checkpoint': str(path.resolve()), 'sha256': sha256(path)})
    require(len(selection) == 60, 'Missing checkpoint selection')
    save_json(output / 'checkpoint_selection.json', {'checkpoints': selection})
    # Complete selection and verify all hashes before starting ANY validation.
    require(all(sha256(r['checkpoint']) == r['sha256'] for r in selection), 'Selected checkpoints changed')
    validation = output / 'validation'
    validation.mkdir()

    def evaluate(row, parent, cells, prefix):
        require(sha256(row['checkpoint']) == row['sha256'], 'Selected checkpoint changed')
        seed = row['train_seed']
        execute([sys.executable, ROOT / 'repro/context/experiment.py', 'eval',
                 '--checkpoint', row['checkpoint'], '--env', executable, '--output', parent,
                 '--run-id', row['run_id'], '--method', row['method'], '--train-seed', seed,
                 '--eval-seed', 1000 + seed, '--cells', cells, '--episodes', 50,
                 '--action-mode', 'stochastic', '--device', 'cpu', '--base-port', 16000 + seed * 100],
                seed, f'{prefix}-{row["run_id"]}')

    def validate(seed):
        for row in selection:
            if row['train_seed'] == seed:
                evaluate(row, validation, protocol['validation_cells'], 'validation')

    lanes(validate)
    report = analyze(validation, protocol_path, output / 'convergence')
    common = report['common_confirmation_budget']
    budgets = ([common] if common is not None and common < 2000000 else []) + [2000000]
    chosen = [r for r in selection if r['budget'] in budgets]
    require(all(sha256(r['checkpoint']) == r['sha256'] for r in chosen), 'Chosen full-grid checkpoints changed')
    save_json(output / 'full_grid_selection.json', {'budgets': budgets, 'checkpoints': chosen,
              'convergence_sha256': sha256(output / 'convergence/summary.json'), 'ood_used_for_selection': False})
    full = output / 'full'
    full.mkdir()
    for budget in budgets:
        (full / f'b{budget}').mkdir()

    def full_evaluation(seed):
        for row in chosen:
            if row['train_seed'] == seed:
                evaluate(row, full / f'b{row["budget"]}', protocol['full_cells'], 'full')

    lanes(full_evaluation)
    for budget in budgets:
        directories = [full / f'b{budget}' / r['run_id'] for r in chosen if r['budget'] == budget]
        execute([sys.executable, ROOT / 'repro/context/experiment.py', 'summarize', '--runs',
                 *directories, '--output', output / f'summary-b{budget}'], 0, f'summarize-b{budget}')
    require(runtime_fingerprint(executable) == snapshot['runtime'], 'Runtime changed during study')
    require(sha256(protocol_path) == snapshot['protocol_sha256']
            and sha256(protocol['validation_cells']) == snapshot['validation_cells_sha256']
            and sha256(protocol['full_cells']) == snapshot['full_cells_sha256'], 'Protocol/cells changed')
    summaries = list(validation.glob('*/summary.json')) + list(full.glob('*/*/summary.json'))
    save_json(output / 'completion.json', {'complete': True, 'training_runs': 3, 'validation_runs': 60,
              'validation_episodes': 27000, 'full_grid_runs': len(chosen),
              'full_grid_episodes': len(chosen) * 14 * 50, 'full_grid_budgets': budgets,
              'common_confirmation_budget': common, 'commands': records,
              'summary_sha256': {str(p): sha256(p) for p in summaries},
              'artifact_sha256': {name: sha256(output / name) for name in
                 ('pretraining_snapshot.json', 'checkpoint_selection.json', 'full_grid_selection.json', 'convergence/summary.json')}})
    print(output / 'completion.json')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        main()
    finally:
        cleanup()
