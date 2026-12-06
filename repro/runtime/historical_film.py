#!/usr/bin/env python3
"""Replay the historical Encoder–FiLM comparison, or retrain it from pinned sources."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
import time

from provision import ROOT, consume, roster

SNAPSHOT = ROOT / 'historical/film'
FILES = {
    'config/ppo/WalkerContext.yaml': '7db7c360a172dbc3a7b6e51fe04341870701abdb9d570da200628564ba89057a',
    'repro/context/experiment.py': 'f73ac66cfd382a3abd260d65c5a394a6c9fb0df63a1be982722072f8e1c284bc',
    'repro/context/learned.py': 'f2bb783d2af63b79b457cd7391368bedd3eea6a5047e28ed699ff7232a10439f',
    'repro/context/film.py': '46d65485f8072adb50e9aedda14d69d8095c55385f7e388f11a028f43e09f7d1',
    'repro/context/checkpoint_convergence.py': '5820e04cf4c4c6518b33c00c14f520b5d65eeece6bdc0e33ba086a0242b09942',
    'repro/context/run_film_study.py': 'fe63de63c349eec98de35f395e383b8933fcf5a5a060fffc0a74fa39e27a880b',
    'repro/context/validation_cells.json': 'bfee30a557973f26e0023f2b58cd6dca96869823f33b63d0666db5fe51c71f58',
    'repro/context/cells.json': 'e283568878af665c6d1149b871537c7393676b972cc4c943e6c95e851bfd4c63',
    'repro/context/film_convergence_protocol.json': 'e1c1194ba9419c5642514846b6aeba9b6b8451948f1ee391c566eac6e50681dd',
}


def verify_snapshot():
    actual = {p.relative_to(SNAPSHOT).as_posix() for p in SNAPSHOT.rglob('*') if p.is_file()}
    if actual != FILES.keys():
        sys.exit(f'Unexpected source roster under {SNAPSHOT}')
    for name, expected in FILES.items():
        path = SNAPSHOT / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            sys.exit(f'Historical FiLM source digest mismatch: {name}')


def verified_asset(path, inventory):
    _, size, digest = inventory[path.relative_to(ROOT).as_posix()]
    with path.open('rb') as stream:
        consume(stream, size, digest, path)
    return path


def retrain(work, env, port, inventory):
    """Generate both cohorts; give the released driver fresh learned runs instead of old paths."""
    foundation = verified_asset(ROOT / 'results/flat-foundation-v1/Walker/checkpoint.pt', inventory)
    prior = verified_asset(ROOT / 'results/context-integrated-v1-study/runtime_fingerprint_v2.json', inventory)
    results = work / 'results'
    runtime_file = results / 'context-integrated-v1-study' / prior.name
    runtime_file.parent.mkdir(parents=True)
    copyfile(prior, runtime_file)
    (work / 'config').symlink_to(SNAPSHOT / 'config', target_is_directory=True)
    os.chdir(work)  # The unmodified budget driver resolves protocol and result paths from cwd.
    import run_film_study as driver
    from experiment import sha256

    # Replace only host scheduling: the historical three fixed GPU/CPU slots are
    # not portable. The original command arguments, checks and selection stay intact.
    driver.lanes = lambda function: [function(seed) for seed in range(3)]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, driver.interrupted)

    def command(argv, seed, logfile):
        argv = list(map(str, argv))
        start = time.monotonic()
        with open(logfile, 'x') as log:
            process = subprocess.Popen(argv, cwd=work, start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            driver.ACTIVE.add(process)
            try:
                code = process.wait(timeout=3600)
            finally:
                driver.kill(process)
                driver.ACTIVE.discard(process)
        if code:
            raise RuntimeError(f'Historical command exited {code}; see {logfile}')
        return dict(command=argv, log=str(logfile), log_sha256=sha256(logfile),
                    seconds=time.monotonic() - start, returncode=code)

    driver.command = command
    experiment = SNAPSHOT / 'repro/context/experiment.py'
    for method, prefix in [('learned', 'context-integrated-v1'), ('film', 'context-film-v1')]:
        init = results / f'context-{method}-init'
        configs = results / ('context-integrated-v1-learned-configs' if method == 'learned' else 'context-film-v1-configs')
        subprocess.run([sys.executable, experiment, 'prepare', '--method', method, '--source', foundation,
                        '--output', init], check=True)
        subprocess.run([sys.executable, experiment, 'configs', '--methods', method, '--checkpoint', init / 'checkpoint.pt',
                        '--output', configs, '--results-dir', results, '--run-prefix', prefix, '--env', env,
                        '--steps', '2000000', '--keep-checkpoints', '21', '--base-port', str(port),
                        '--device', 'cuda:0'], check=True)
        manifest = configs / 'runs.json'
        if method == 'learned':
            for run in json.loads(manifest.read_text())['runs']:
                command(run['command'], run['train_seed'], configs / (run['run_id'] + '.log'))
        else:
            sys.argv = ['run_film_study.py', '--film-manifest', str(manifest), '--output', str(work / 'study')]
            driver.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, help='New directory, separate from the source snapshot and archived inputs')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--check-snapshot', action='store_true', help='Verify the nine source files without assets or ML-Agents')
    mode.add_argument('--full-only', action='store_true', help='Replay the 12 selected 14-cell evaluations; skip budget selection')
    mode.add_argument('--train', action='store_true', help='Retrain learned and FiLM on one visible GPU, then select and score')
    ap.add_argument('--port', type=int, default=17300)
    args = ap.parse_args()
    verify_snapshot()
    if args.check_snapshot:
        print(f'Historical FiLM snapshot: {len(FILES)} source files verified')
        return
    if args.out is None:
        ap.error('--out is required for evaluation or training')
    out = args.out.resolve()
    inventory = roster()
    reserved = {ROOT / 'historical', ROOT / 'builds'} | {
        ROOT / 'results' / p.parts[1] for p in map(Path, inventory) if p.parts[0] == 'results'}
    if any(out.is_relative_to(path) for path in reserved):
        ap.error('Use a new output outside the snapshot and restored asset directories')
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    scripts = SNAPSHOT / 'repro/context'
    sys.path.insert(0, str(scripts))
    from experiment import runtime_fingerprint
    env = ROOT / 'builds/walker-integrated-context/Walker.x86_64'
    runtime = runtime_fingerprint(env)['env_runtime_sha256']
    if runtime != '16cdb27a8aa1cb5bf3dc8d5e1743ef9cd692e9c61cd3258c572ab173cc87051f':
        sys.exit('Wrong two-factor 249-D Player')
    out.mkdir(exist_ok=False, parents=True)
    # Original protocol fields name the cells relative to this working directory.
    (out / 'repro').symlink_to(SNAPSHOT / 'repro', target_is_directory=True)
    if args.train:
        retrain(out, env, args.port, inventory)
        return
    archive = ROOT / 'results/context-film-v1-study'
    selection = verified_asset(archive / 'checkpoint_selection.json', inventory)
    snapshot = verified_asset(archive / 'pretraining_snapshot.json', inventory)
    records = json.loads(selection.read_text())['checkpoints']
    budgets = list(range(200000, 2000001, 200000))
    if sorted((r['method'], r['train_seed'], r['budget']) for r in records) != sorted(
            (m, s, b) for m in ('film', 'learned') for s in range(3) for b in budgets):
        sys.exit('Wrong historical checkpoint roster')
    paths = {}
    for row in records:
        tail = row['checkpoint'].split('/results/', 1)[1]
        cp = (ROOT / 'results' / tail).resolve(strict=True)
        if ROOT / 'results' not in cp.parents:
            sys.exit('Unrecognized checkpoint path')
        if inventory[cp.relative_to(ROOT).as_posix()][2] != row['sha256']:
            sys.exit('Historical selection and runtime inventory disagree')
        verified_asset(cp, inventory)
        paths[row['run_id']] = cp
    # The original analyzer binds the selection, runtime and protocol before reading scores.
    # Preserve the original snapshot verbatim; relocate only the data pointers in the new study.
    copyfile(snapshot, out / 'pretraining_snapshot.json')
    with (out / 'checkpoint_selection.json').open('x') as f:
        json.dump({'checkpoints': [dict(r, checkpoint=str(paths[r['run_id']])) for r in records]}, f, indent=2)

    def score(row, phase, cells):
        seed = row['train_seed']
        subprocess.run([sys.executable, scripts / 'experiment.py', 'eval', '--checkpoint', paths[row['run_id']],
                        '--env', env, '--method', row['method'], '--output', out / phase,
                        '--run-id', row['run_id'], '--train-seed', str(seed), '--eval-seed', str(1000 + seed),
                        '--cells', scripts / cells, '--episodes', '50', '--action-mode', 'stochastic',
                        '--device', 'cpu', '--base-port', str(args.port)], cwd=out, check=True)

    if args.full_only:
        archived = json.loads(verified_asset(archive / 'full_grid_selection.json', inventory).read_text())
        chosen = archived['budgets']
        if (chosen != [1200000, 2000000] or archived['ood_used_for_selection'] or
                archived['checkpoints'] != [r for r in records if r['budget'] in chosen]):
            sys.exit('Unexpected historical full-grid selection')
    else:
        for row in records:
            score(row, 'validation', 'validation_cells.json')
        subprocess.run([sys.executable, scripts / 'checkpoint_convergence.py', '--validation', out / 'validation',
                        '--protocol', scripts / 'film_convergence_protocol.json', '--output', out / 'convergence'],
                       cwd=out, check=True)
        early = json.loads((out / 'convergence/summary.json').read_text())['common_confirmation_budget']
        chosen = ([early] if early is not None and early < 2000000 else []) + [2000000]
    for budget in chosen:
        rows = [r for r in records if r['budget'] == budget]
        for row in rows:
            score(row, 'full', 'cells.json')
        subprocess.run([sys.executable, scripts / 'experiment.py', 'summarize', '--runs',
                        *(out / 'full' / r['run_id'] for r in rows), '--output', out / f'summary-b{budget}'],
                       cwd=out, check=True)


if __name__ == '__main__':
    main()
