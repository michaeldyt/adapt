#!/usr/bin/env python3
"""Train and evaluate the seven policy variants with the repository trainers and Unity Players."""
import argparse
import csv
import os
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'repro/context'))
from body_study import BASE, load, plan, train
from experiment import fresh_directory, require, runtime_fingerprint, save_json, sha256
from study_protocol import ARMS, CONTROLS, COST, MANIFEST, METHOD, locked as target_inputs


def runtime():
    release = load(MANIFEST)
    spec = ROOT / release['protocol']['path']
    require(sha256(spec) == release['protocol']['sha256'], 'Unexpected target protocol')
    p = load(spec)
    for role, record in release['players'].items():
        require(p[role + '_env'] == record['path'] and
                runtime_fingerprint(ROOT / record['path'])['env_runtime_sha256'] ==
                p[role + '_runtime'] == record['runtime_sha256'], f'Wrong {role} Player')
    return release, p


def train_sources(args):
    from body_policy import prepare_body
    release, _ = runtime()
    study = args.study.resolve()
    encoder = args.encoder.resolve() if args.encoder else ROOT / release['encoder']['path']
    if not args.encoder:
        require(sha256(encoder) == release['encoder']['sha256'], 'Unmatched archived encoder')
    p, m = plan(study, ROOT / release['players']['eval']['path'], ARMS)
    m['encoder_sha256'] = sha256(encoder)
    m['initializations'] = {}
    for method in ARMS:
        path = prepare_body(method, BASE, study / 'inits' / method / 'checkpoint.pt',
                            encoder if method == METHOD else None)
        m['initializations'][method] = sha256(path)
    save_json(study / 'plan.json', m)
    cpus = args.cpus or ','.join(map(str, sorted(os.sched_getaffinity(0))[:4]))
    for seed, method in product(p['seeds'], ARMS):
        run = study / 'runs' / f'{method}-s{seed}'
        train(study, m, p, seed, method, run, dict(lane=0, gpu=0, cpus=cpus), args.port)
        print('TRAINED', method, seed, flush=True)


def archived_sources():
    sources = {}
    with (ROOT / 'docs/final_body_grid_sources.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = f"{row['method']}-s{row['seed']}"
            r = dict(checkpoint=str(ROOT / row['checkpoint']), sha256=row['checkpoint_sha256'],
                     global_step=int(row['global_step']))
            require(sources.setdefault(key, r) == r, 'Inconsistent source registry: ' + key)
    return sources


def target_plan(args):
    release, p = runtime()
    for axis in ('damping', 'slope'):
        original, _ = target_inputs(COST / axis)
        require(all(original[k] == p[k] for k in (*CONTROLS, 'budgets', 'thresholds_pct', 'confirm_nodes')) and
                original['cells'] == [c for c in p['cells'] if c['cell'] == axis + '-high'],
                'Control and WM target protocols do not match')
    keys = [f'{arm}-s{seed}' for arm, seed in product(ARMS, p['seeds'])]
    if args.trained:
        source_dir = args.trained.resolve()
        sources = {}
        for key in keys:
            record = load(source_dir / 'runs' / key / 'trained.json')
            sources[key] = {k: record[k] for k in ('checkpoint', 'sha256', 'global_step')}
    else:
        sources = archived_sources()
    require(set(sources) == set(keys), 'Expected exactly seven policies × three source seeds')
    for key, rec in sources.items():
        require(1000000 <= rec['global_step'] <= 1001000 and sha256(rec['checkpoint']) == rec['sha256'],
                'Source checkpoint does not match: ' + key)
    decoder = ROOT / release['decoder']['path']
    require(sha256(decoder) == release['decoder']['sha256'], 'Wrong common runner decoder')
    out = fresh_directory(args.study)
    p.update(study=out.name, arms={a: a for a in ARMS},
             sources={a: str(Path(sources[a + '-s0']['checkpoint']).parents[7]) for a in ARMS},
             primary='Paired first visit and full target adaptation on two named targets.')
    save_json(out / 'adapt_protocol.json', p)
    save_json(out / 'plan.json', dict(protocol_sha256=sha256(out / 'adapt_protocol.json'),
                                      sources=sources, decoder=str(decoder)))
    print(f'Prepared {len(sources)} sources × {len(p["cells"])} targets: {out}')


def serial_targets(args):
    """Same subprocess worker as adapt_study.run; inherit caller's X display/affinity."""
    import subprocess
    from adapt_study import HERE, jobdir
    out = args.study.resolve()
    p, m = target_inputs(out)
    runtime()
    reference = load(COST / 'slope/training.json')
    require(sha256(m['decoder']) == reference['decoder_sha256'] and all(
        sha256(HERE / filename) == h for filename, h in reference['code'].items()), 'Target learner changed')
    require(not any((out / name).exists() for name in ('training.json', 'zero', 'adapt')),
            'Use a fresh target plan for a new run')
    save_json(out / 'training.json', reference)
    for stage, seed, cell, arm in product(('zero', 'adapt'), p['seeds'], p['cells'], p['arms']):
        directory = jobdir(out, stage, arm, seed, cell['cell'])
        attempt = fresh_directory(directory / 'attempt-0001')
        subprocess.run([sys.executable, HERE / 'adapt_study.py', 'worker', '--study', out, '--stage', stage,
                        '--arm', arm, '--seed', str(seed), '--direction', cell['cell'], '--out', attempt,
                        '--port', str(args.port)], check=True)
        save_json(directory / 'completed.json', dict(attempt=attempt.name))


def score_endpoint(args):
    import torch
    from adapt_score import evaluate_body_cells
    from adapt_study import result
    release, p = runtime()
    study = ((ROOT / release['protocol']['path']).parent if args.method == METHOD
             else COST / args.target.split('-')[0])
    old, metadata = target_inputs(study)
    cell, = [c for c in old['cells'] if c['cell'] == args.target]
    src = archived_sources()[f'{args.method}-s{args.seed}']
    require(src['sha256'] == metadata['sources'][f'{args.method}-s{args.seed}']['sha256'], 'Wrong source')
    d = result(study, 'adapt', args.method, args.seed, args.target)
    end = load(d / 'curve.json')[-1]
    path = d / 'actor-262144.pt'
    require(end['budget'] == 262144 and end['transitions'] == 262150 and sha256(path) == end['actor_sha256'],
            'Wrong adaptation endpoint')
    out = fresh_directory(args.out)
    evaluate_body_cells(p, dict(env=str(ROOT / p['eval_env']), cells=[cell]), args.seed, args.method,
                        out, args.port, torch.load(path, map_location='cpu', weights_only=True))
    save_json(out / 'provenance.json', dict(source_sha256=src['sha256'], actor_sha256=end['actor_sha256'],
                                            actual=end['transitions'], method=args.method, seed=args.seed,
                                            target=args.target, eval_runtime=p['eval_runtime']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='phase', required=True)
    s = sub.add_parser('source', help='Train 21 fresh source policies serially on one GPU')
    s.add_argument('--study', type=Path, required=True)
    s.add_argument('--encoder', type=Path, help='Newly fitted velocity.pt (default: pinned archived encoder)')
    s.add_argument('--cpus', help='taskset range (default: first four CPUs from affinity)')
    s.add_argument('--port', type=int, default=27400)
    s.set_defaults(func=train_sources)
    t = sub.add_parser('targets', help='Create an all-arm plan for adapt_study.py')
    t.add_argument('--study', type=Path, required=True)
    t.add_argument('--trained', type=Path, help='New source study; default: the 21 archived source checkpoints')
    t.set_defaults(func=target_plan)
    r = sub.add_parser('run', help='Score zero, then adapt all 42 runs serially using the original workers')
    r.add_argument('--study', type=Path, required=True)
    r.add_argument('--port', type=int, default=28500)
    r.set_defaults(func=serial_targets)
    e = sub.add_parser('endpoint', help='Score an original target actor without continuing PPO')
    e.add_argument('--out', type=Path, required=True)
    e.add_argument('--seed', choices=range(3), type=int, required=True)
    e.add_argument('--target', choices=['slope-high', 'damping-high'], required=True)
    e.add_argument('--method', choices=ARMS, required=True)
    e.add_argument('--port', type=int, default=28500)
    e.set_defaults(func=score_endpoint)
    args = ap.parse_args()
    args.func(args)
