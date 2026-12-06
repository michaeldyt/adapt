#!/usr/bin/env python3
"""Append private same-point velocity labels to the exact body-world-joints-v2 rows, or fail closed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from body_world_pretrain import SEED_BASE, lane
from experiment import HERE, ROOT, fresh_directory, require, runtime_fingerprint, save_json, sha256
from factorial_study import level_pool
from pretrain_dynamics import POOL, QUOTA

# These hashes identify the historical comparison rows, not a freshly generated look-alike.
REFERENCE_DATASET = '7e560a2582bd5d52d1593a1df18f53e425adfb8cfbe5b4035a49de0ed998002a'
REFERENCE_PROTOCOL = '75f424702369ee4ed2f7d79f568014183349e81a882dc5c7aadea238c608191e'
ROW_FIELDS = ('state', 'action', 'position_m', 'next_position_m', 'agent_id', 'episode', 'action_step', 'next_step')


def write_matched(reference, shard, path, points, rows, velocity, following_velocity):
    """Never attach velocities to historical rows based on seeds, row counts or index alone."""
    source = reference / shard['data_file']
    require(sha256(source) == shard['sha256'], f'Corrupt v2 reference: {source}')
    require(points == shard['points'], f'Point layout differs from {source}')
    with np.load(source, allow_pickle=False) as old:
        require(set(old.files) == set(rows) == set(ROW_FIELDS), f'Unexpected row fields for {source}')
        for key in ROW_FIELDS:
            actual, expected = rows[key], old[key]
            require(actual.shape == expected.shape and actual.dtype == expected.dtype and actual.itemsize == 4,
                    f'Replay schema differs: {source} {key}')
            # Compare individual 32-bit words, including signed zero, with no tolerance.
            a, b = actual.view(np.uint32), expected.view(np.uint32)
            if not np.array_equal(a, b):
                index = np.unravel_index(np.argmax(a != b), a.shape)
                raise ValueError(f'v2 replay diverged: {source} {key}{index}: '
                                 f'replay={actual[index]!r} (0x{a[index]:08x}) vs '
                                 f'reference={expected[index]!r} (0x{b[index]:08x}); no matched label written')
    for v in (velocity, following_velocity):
        require(v.shape == (shard['transitions'], 16, 3) and v.dtype == np.float32 and np.isfinite(v).all(),
                f'Invalid velocity labels: {source}')
    np.savez(path, current_velocity_mps=velocity, next_velocity_mps=following_velocity)
    return dict(reference_sha256=shard['sha256'], bitwise_matched_rows=shard['transitions'])


def run(args):
    start = time.monotonic()
    require(0 < args.lanes <= 64 and 1024 <= args.base_port <= 65536 - args.lanes, 'Invalid lanes or port')
    env, reference = args.env.resolve(strict=True), args.reference.resolve(strict=True)
    require(reference != args.output.resolve() and reference not in args.output.resolve().parents,
            'Velocity output must be outside the historical dataset')
    require(sha256(reference / 'dataset.json') == REFERENCE_DATASET and
            sha256(reference / 'protocol.json') == REFERENCE_PROTOCOL, 'Expected original body-world-joints-v2')
    source = json.loads((reference / 'dataset.json').read_text())
    protocol = json.loads((reference / 'protocol.json').read_text())
    training = json.loads((HERE / 'factorial_protocol.json').read_text())['training']
    foundation = ROOT / training['foundation']
    require(sha256(foundation) == protocol['foundation_sha256'] == training['foundation_sha256'],
            'Frozen Stage 1 foundation changed')
    pool = level_pool(POOL, [])  # Only the ID training grid; no evaluation-grid data are loaded.
    require(sha256(POOL) == protocol['pool_sha256'] and QUOTA == protocol['rows_per_level'] and
            SEED_BASE == protocol['split_seed_base'], 'v2 pool, quotas or seeds changed')
    shards = {(r['split'], r['level_id']): r for r in source['shards']}
    jobs = []
    for split, quota in QUOTA.items():
        for level, (slope, friction) in enumerate(pool):
            shard = shards[split, level]
            seed = SEED_BASE[split] + level
            require((shard['slope_degrees'], shard['friction_scale'], shard['transitions']) == (slope, friction, quota)
                    and (shard['unity_seed'], shard['dynamics_seed'], shard['action_seed']) == (seed, seed+1000, seed+2000)
                    and shard['data_file'] == f'data/{split}/{level:02d}/transitions.npz'
                    and shard['points'] == source['points'], f'Unexpected v2 shard metadata: {split}/{level}')
            jobs.append((split, level, slope, friction, partial(write_matched, reference, shard)))
    require(len(jobs) == len(shards) == len(source['shards']) == 128, 'Incomplete v2 reference')
    runtime = runtime_fingerprint(env)
    original = json.loads((reference / 'runtime.json').read_text())
    dll = f'{env.stem}_Data/Managed/Assembly-CSharp.dll'
    def files(r):
        return {f['path']: f['sha256'] for f in r['env_runtime_manifest']}
    old_files, new_files = files(original), files(runtime)
    require(old_files.keys() == new_files.keys() and {k for k in old_files if old_files[k] != new_files[k]} == {dll},
            'Velocity Player must differ from the v2 collection runtime only in the instrumented game DLL')
    build = json.loads((env.parent / 'body-joint-velocity-build.json').read_text())
    require(build['game_dll_sha256'] == new_files[dll], 'Velocity Player game DLL does not match its build record')
    output = fresh_directory(args.output)
    save_json(output / 'runtime.json', runtime)
    save_json(output / 'protocol.json', dict(version='body-velocity-labels-v1', reference=str(reference),
              reference_dataset_sha256=REFERENCE_DATASET, reference_protocol_sha256=REFERENCE_PROTOCOL,
              env=str(env), runtime_sha256=runtime['env_runtime_sha256'], build=build,
              pool_sha256=protocol['pool_sha256'], foundation_sha256=protocol['foundation_sha256'],
              collector_sha256=sha256(HERE / 'body_world_pretrain.py'), replay_sha256=sha256(Path(__file__)),
              labels='Rigidbody.GetPointVelocity at child Joint.anchor or hips origin, projected on the fixed '
                     'route right/normal/forward axes. Current and subsequent surviving decisions; metres/second.',
              lanes=args.lanes, base_port=args.base_port))
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    with ProcessPoolExecutor(args.lanes, mp_context=mp.get_context('spawn')) as workers:
        futures = [workers.submit(lane, i, args.lanes, env, output, args.base_port, foundation, jobs[i::args.lanes])
                   for i in range(args.lanes)]
        records = sorted((r for f in futures for r in f.result()), key=lambda r: (r['split'], r['level_id']))
    require(len(records) == 128 and {r['data_file'] for r in records} == {s['data_file'] for s in source['shards']},
            'Incomplete velocity replay')
    for r in records:
        ref = shards[r['split'], r['level_id']]
        require(r['layout_sha256'] == ref['layout_sha256'] and r['reference_sha256'] == ref['sha256']
                and r['bitwise_matched_rows'] == ref['transitions'], f'Unmatched shard: {r["data_file"]}')
    total = sum(r['bitwise_matched_rows'] for r in records)
    save_json(output / 'dataset.json', dict(reference_dataset_sha256=REFERENCE_DATASET, points=source['points'],
              shards=records, parity=dict(comparison='bitwise equality in original order', fields=ROW_FIELDS,
              shards=len(records), transitions=total), protocol_sha256=sha256(output / 'protocol.json'),
              collection_seconds=time.monotonic() - start))
    print(f'{len(records)} v2 shards, {total} bitwise-identical transitions: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lanes', type=int, default=4)
    parser.add_argument('--base-port', type=int, default=27300)
    run(parser.parse_args())
