#!/usr/bin/env python3
"""Relocate dense study inputs, retaining the historical worker, panels, RNG and parity checks."""
import argparse
import os
import sys
from itertools import product
from pathlib import Path

from study import ROOT, COST, METHOD, archived_sources, fresh_directory, load, require, runtime, save_json, sha256, target_inputs, CONTROLS
from adapt_study import DESIGN, HERE, result
from body_study import execute
from uphill_dense_retest import BLOCK, CELLS, DENSE_END, METHODS, PANELS, REPEATS


def prepare(out):
    release, proto = runtime()
    width = (ROOT / release['protocol']['path']).parent
    sources = archived_sources()
    refs, selected = {}, {}
    lock = load(width / 'training.json')
    decoder = ROOT / release['decoder']['path']
    require(sha256(decoder) == lock['decoder_sha256'] == release['decoder']['sha256'] and
            all(sha256(HERE / k) == h for k, h in lock['code'].items()), 'Changed historical learner')
    require(proto['train_seed_offset'] == REPEATS['replay'] and proto['rollout'] == BLOCK and
            proto['seeds'] == [0, 1, 2] and proto['budgets'][-1] == 262144, 'Wrong transfer reference')
    require({c['cell']: c for c in proto['cells']} == {
        'slope-high': dict(cell='slope-high', slope=9, friction=.85, body=[1.4, 1, 1, 1, 1]),
        'damping-high': dict(cell='damping-high', slope=3, friction=.85, body=[1.85, 1, 1, 1, 1]),
    }, 'Wrong target')
    for target, method, seed in product(CELLS, METHODS, proto['seeds']):
        key = f'{method}-s{seed}'
        original = width if method == METHOD else COST / target.split('-')[0]
        p, plan = target_inputs(original)
        require(all(p[k] == proto[k] for k in (*CONTROLS, 'budgets', 'thresholds_pct', 'confirm_nodes')) and
                next(c for c in p['cells'] if c['cell'] == target) == next(c for c in proto['cells'] if c['cell'] == target)
                and load(original / 'training.json') == lock, 'Unmatched archived study')
        rec, old = sources[key], plan['sources'][key]
        require(1000000 <= rec['global_step'] <= 1001000 and
                (method != METHOD or rec['sha256'] == release['sources'][str(seed)]['sha256']),
                'Wrong released source: ' + key)
        require(rec['sha256'] == old['sha256'] and rec['global_step'] == old['global_step'] and
                (key in selected or sha256(rec['checkpoint']) == rec['sha256']), 'Unmatched source: ' + key)
        selected[key] = rec
        d = result(original, 'adapt', method, seed, target)
        refs[f'{key}-{target}'] = dict(folder=str(d), curve_sha256=sha256(d / 'curve.json'),
                                        updates_sha256=sha256(d / 'updates.json'))
    fresh_directory(out)
    save_json(out / 'design.json', dict(coarse_budgets=proto['budgets'], dense_end=DENSE_END, block=BLOCK,
              panels=PANELS, quota_per_agent=10, repeat_offsets=REPEATS, references=refs,
              code={**lock['code'], 'adapt_score.py': sha256(HERE / 'adapt_score.py')}))
    budgets = sorted(set(proto['budgets']) | set(range(0, DENSE_END + 1, BLOCK)))
    for name, offset in REPEATS.items():
        d = fresh_directory(out / name)
        p = dict(proto, study='dense-' + name, arms={m: m for m in METHODS}, budgets=budgets,
                 sources={m: str(Path(selected[m + '-s0']['checkpoint']).parents[7]) for m in METHODS},
                 train_seed_offset=offset, eval_seed_offset=PANELS[0], episodes_per_agent=10)
        save_json(d / DESIGN.name, p)
        save_json(d / 'plan.json', dict(sources=selected, decoder=str(decoder), protocol_sha256=sha256(d / DESIGN.name)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study', type=Path, required=True)
    ap.add_argument('--plan-only', action='store_true', help='Verify inputs and write new plans; do not launch workers')
    ap.add_argument('--port', type=int, default=30210)
    ap.add_argument('--cpus', help='Worker affinity (default: first four allowed CPUs)')
    a = ap.parse_args()
    out = a.study.resolve()
    prepare(out)
    if not a.plan_only:
        cpus = a.cpus or ','.join(map(str, sorted(os.sched_getaffinity(0))[:4]))
        for name, target, seed, arm in product(REPEATS, CELLS, range(3), METHODS):
            job = fresh_directory(out / name / 'jobs' / f'{arm}-s{seed}-{target}')
            execute(dict(gpu=0, lane=0, cpus=cpus), job,
                    [sys.executable, HERE / 'uphill_dense_retest.py', 'worker', '--study', out, '--repeat', name,
                     '--target', target, '--arm', arm, '--seed', seed, '--port', a.port], 14400)
