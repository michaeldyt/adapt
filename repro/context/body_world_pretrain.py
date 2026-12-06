#!/usr/bin/env python3
"""Fit the body-world predictor on real frozen-foundation transitions from the training grid only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from body_world import BodyWorld
from experiment import (HERE, ROOT, ROUTE, RouteReader, fresh_directory, load_checkpoint, make_policy,
                        require, runtime_fingerprint, save_json, sha256, strict_load, torch_setup)
from factorial_study import level_pool, physics
from pretrain_dynamics import BATCH, LR, MODEL_SEED, ORDER_SEED, POOL, QUOTA, ROLL_IN_STEPS, fit_buffers

# Preregistered, not selected on held-out labels or downstream PPO scores.
EPOCHS = 600
SEED_BASE = {'train': 91000, 'validation': 191000}
BODY = ('damper_scale', 'left_arm_scale', 'right_arm_scale', 'left_leg_scale', 'right_leg_scale')
PARAM = ('walker_damper_scale', 'walker_left_arm_mass', 'walker_right_arm_mass',
         'walker_left_leg_mass', 'walker_right_leg_mass')
LOW = np.array([1., .75, .75, .75, .75])
HIGH = np.array([1.8, 1.25, 1.25, 1.25, 1.25])
RAW_SCALE = np.array([1., .25, .25, .25, .25])


def in_range(values):
    return ((values >= LOW - 1e-6) & (values <= HIGH + 1e-6)).all()


def markers(path, spec, with_velocity=False):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        roster = list(csv.DictReader(stream, delimiter='\t'))
    kinds = [r['kind'] for r in roster]
    selected = [i for i, k in enumerate(kinds) if k != 'endpoint']
    require([kinds[i] for i in selected] == ['root'] + ['ConfigurableJoint'] * 15
            and roster[selected[0]]['name'] == 'hips'
            and len({r['name'] for r in roster}) == len(roster), f'Unexpected joint layout {roster}')
    width = 250 + (6 if with_velocity else 3) * len(roster)
    require(len(spec.observation_specs) == 1 and spec.observation_specs[0].shape == (width,)
            and spec.action_spec.continuous_size == 39 and spec.action_spec.discrete_size == 0,
            f'Expected the private {width}-D body-context Player (point velocities: {with_velocity})')
    return roster, selected


def collect(env, output, port, policy, split, level, slope, friction, velocity_writer=None):
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    directory = fresh_directory(output / 'data' / split / f'{level:02d}')
    route, layout = directory / 'route.csv', directory / 'markers.tsv'
    seed = SEED_BASE[split] + level
    values = dict(**ROUTE, terrain_randomize=0., context_mode=1., terrain_seed=seed,
                  walker_dynamics_seed=seed + 1000, slope_degrees=slope, friction_scale=friction)
    for key, low, high in zip(PARAM, LOW, HIGH):
        values.update({key + '_min': low, key + '_max': high})
    params, engine, stats = EnvironmentParametersChannel(), EngineConfigurationChannel(), StatsSideChannel()
    for k, v in values.items():
        params.set_float_parameter(k, float(v))
    engine.set_configuration_parameters(width=84, height=84, quality_level=5, time_scale=20,
                                         target_frame_rate=-1, capture_frame_rate=60)
    sim = UnityEnvironment(file_name=str(env), base_port=port, seed=seed, no_graphics=True, timeout_wait=120,
                           side_channels=[params, engine, stats], log_folder=str(directory),
                           additional_args=['-batchmode', '-nographics', '--route-csv', str(route),
                                            '--joint-layout', str(layout)])
    n = QUOTA[split]
    state = np.empty((n, 250), np.float32)
    action = np.empty((n, 39), np.float32)
    position = np.empty((n, 16, 3), np.float32)
    following = np.empty_like(position)
    with_velocity = velocity_writer is not None
    if with_velocity:
        velocity, following_velocity = np.empty_like(position), np.empty_like(position)
    agent_id, episode, action_step, next_step = (np.empty(n, np.int32) for _ in range(4))
    pending, seen = {}, set()
    ordinal, rejected = Counter(), Counter()
    size = tick = issued = 0
    reader = RouteReader(route)
    try:
        sim.reset()
        behavior, = sim.behavior_specs
        require(behavior.split('?')[0] == 'Walker', f'Unexpected behavior {behavior}')
        roster, selected = markers(layout, sim.behavior_specs[behavior], with_velocity)
        pos_end = 250 + 3 * len(roster)
        terrain = [np.log(friction), slope / 15]
        torch.manual_seed(seed + 2000)
        while True:
            require(tick < 50000, f'Collection stalled in {directory}')
            d, t = sim.get_steps(behavior)
            # A new episode may also have a decision *in this same message*.
            for a, cut in zip(t.agent_id, t.interrupted):
                if pending.pop(a, None) is not None:
                    rejected['interrupted' if cut else 'terminal'] += 1
                ordinal[a] += 1
            wire = d.obs[0]
            raw = wire[:, :250]
            require(np.isfinite(wire).all() and np.allclose(raw[:, 243:245], terrain, rtol=0, atol=1e-6)
                    and in_range(1 + raw[:, 245:] * RAW_SCALE), 'Wrong physical state/context on wire')
            if tick == 0 and len(d) > 1:
                require(len(np.unique(raw[:, 245:], axis=0)) == len(d), 'Cloned dynamics RNG across Walker instances')
            seen.update(map(tuple, raw[:, 245:]))
            xyz = wire[:, 250:pos_end].reshape(len(d), len(roster), 3)[:, selected, :]
            if with_velocity:
                vel = wire[:, pos_end:].reshape(len(d), len(roster), 3)[:, selected, :]
            for row, a in enumerate(d.agent_id):
                prev = pending.pop(a, None)
                if prev is None:
                    continue
                if size == n:
                    rejected['over_quota'] += 1
                    continue
                x, u, p, when, prev_vel = prev
                require(np.array_equal(x[243:], raw[row, 243:]) and tick > when,
                        'Context changed between successive decisions without a terminal')
                state[size], action[size], position[size], following[size] = x, u, p, xyz[row]
                if with_velocity:
                    velocity[size], following_velocity[size] = prev_vel, vel[row]
                agent_id[size], episode[size], action_step[size], next_step[size] = a, ordinal[a], when, tick
                size += 1
            if size == n:
                # Short validation shards can reach their row quota before the first finish.
                # Keep acting solely for route evidence in this case; never take extra labels.
                reader.update()
                if any(r['outcome'] != 'interrupted' for r in reader.rows):
                    break
            if len(d):
                # Use the unmigrated, state-only 243-D Stage 1 policy, never the private markers/context.
                d.obs[0] = raw[:, :243]
                with torch.inference_mode():
                    command = policy.get_action(d).env_action
                u = command.continuous
                require(u.shape == (len(d), 39) and np.isfinite(u).all() and (np.abs(u) <= 1).all(),
                        'Invalid executed normalized actuator commands')
                sim.set_actions(behavior, command)
                if size < n and tick >= ROLL_IN_STEPS:
                    for row, (a, x, cmd, p) in enumerate(zip(d.agent_id, raw, u, xyz)):
                        require(a not in pending, 'Duplicate pending action')
                        pending[a] = (x, cmd, p, tick, vel[row] if with_velocity else None)
                    issued += len(d)
            sim.step()
            stats.get_and_reset_stats()
            tick += 1
    finally:
        sim.close()

    rejected['pending_at_close'] = len(pending)
    require(size + sum(rejected.values()) == issued, 'Unaccounted action/label pairs')
    reader.update()
    finished = [r for r in reader.rows if r['outcome'] != 'interrupted']
    require(finished, f'No completed route physics in {directory}')
    draws = 1 + np.asarray(list(seen)) * RAW_SCALE
    mass = []
    matched = 0
    for row in finished:
        physics(row, slope, friction, 1)
        actual = np.array([float(row[k]) for k in BODY])
        require(in_range(actual), f'Out-of-range body in completed route: {row}')
        # Routes can also finish before their first decision (there is no corresponding wire row).
        matched += int(np.any(np.all(np.abs(draws - actual) <= 1e-6, axis=1)))
        mass.append(float(row['total_mass']))
    require(matched > 0, f'No completed route matches the physical context observed by Walker in {directory}')
    require(np.isfinite(mass).all() and min(mass) > 0, 'Invalid applied total body mass')
    path = directory / 'transitions.npz'
    rows = dict(state=state, action=action, position_m=position, next_position_m=following,
                agent_id=agent_id, episode=episode, action_step=action_step, next_step=next_step)
    points = [roster[i] for i in selected]
    if with_velocity:
        extra = velocity_writer(path, points, rows, velocity, following_velocity)
    else:
        np.savez(path, **rows)
        extra = {}
    return dict(split=split, level_id=level, slope_degrees=slope, friction_scale=friction,
                unity_seed=seed, dynamics_seed=seed + 1000, action_seed=seed + 2000,
                transitions=n, contributing_episodes=len(np.unique(np.stack((agent_id, episode), 1), axis=0)),
                issued_after_roll_in=issued, rejected=dict(rejected), completed_routes=len(finished),
                routes_with_observed_body=matched,
                applied_total_mass_range=[min(mass), max(mass)], points=points,
                route_sha256=sha256(route), layout_sha256=sha256(layout),
                data_file=str(path.relative_to(output)), sha256=sha256(path), **extra)


def lane(idx, lanes, env, output, port, foundation, jobs):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    cpus = np.array_split(sorted(os.sched_getaffinity(0)), lanes)[idx]
    if len(cpus):
        os.sched_setaffinity(0, cpus.tolist())
    torch_setup('cpu', 0)
    policy = make_policy(243)
    strict_load(policy.actor, load_checkpoint(foundation, torch)['Policy'])
    policy.actor.eval().requires_grad_(False)
    records = []
    for job in jobs:
        split, level = job[:2]
        records.append(collect(env, output, port + idx, policy, *job))
        print(f'{split} level {level}: {records[-1]["transitions"]} transitions', flush=True)
    return records


def dataset(output, records):
    inputs = torch.empty((sum(r['transitions'] for r in records), 289))
    delta = torch.empty((len(inputs), 48))
    start = 0
    for r in records:
        path = output / r['data_file']
        require(sha256(path) == r['sha256'], f'Changed dataset shard {path}')
        end = start + r['transitions']
        with np.load(path, allow_pickle=False) as a:
            inputs[start:end, :250] = torch.from_numpy(a['state'])
            inputs[start:end, 250:] = torch.from_numpy(a['action'])
            delta[start:end] = torch.from_numpy((a['next_position_m'] - a['position_m']).reshape(-1, 48))
        start = end
    # Count body vectors once per distinct draw, not once per foundation time step.
    draws = np.unique(inputs[:, 245:250].numpy(), axis=0)
    physical = 1 + draws * RAW_SCALE
    require(in_range(physical) and np.all(physical.std(0) > .1 * (HIGH - LOW))
            and np.linalg.matrix_rank(np.cov(physical.T)) == 5, 'Body draws are degenerate or outside ID ranges')
    masses = [m for r in records for m in r['applied_total_mass_range']]
    require(np.ptp(masses) > 0, 'Applied total mass did not vary')
    return inputs, delta, set(map(tuple, draws)), dict(unique_body_draws=len(draws), keys=BODY,
        minimum=physical.min(0).tolist(), maximum=physical.max(0).tolist(),
        correlation=np.corrcoef(physical.T).tolist(), total_mass_range=[min(masses), max(masses)])


@torch.no_grad()
def evaluate(model, x, y, device):
    x = x.to(device)
    y = y.to(device)
    raw, u = x[:, :250], x[:, 250:]
    pred = model(raw, u)
    baseline = torch.zeros_like(y)
    nominal = raw.clone()
    nominal[:, 243:] = 0
    body_nominal = raw.clone()
    body_nominal[:, 245:] = 0
    errors = {'trained': pred - y, 'persistence': baseline - y, 'train_mean': model.target_mean - y,
              'nominal_context_query': model(nominal, u) - y, 'nominal_body_query': model(body_nominal, u) - y}
    return {k: {'rmse_m': float(e.double().square().mean().sqrt()),
                'point_rmse_m': e.reshape(-1, 16, 3).double().square().mean((0, 2)).sqrt().tolist()}
            for k, e in errors.items()}


def train(output, groups, device):
    torch_setup('cpu', MODEL_SEED)
    model = BodyWorld()
    x, y, train_draws, train_stats = dataset(output, groups['train'])
    fit_buffers(model, x, y)
    variance = float(model.pc_scale.double().square().sum() / y.double().var(0, unbiased=False).sum())
    x = x.sub_(model.input_mean).div_(model.input_scale).to(device)
    y = y.sub_(model.target_mean).div_(model.target_scale).to(device)
    model.to(device)
    adam = torch.optim.Adam(model.parameters(), lr=LR)
    order = torch.Generator(device=device).manual_seed(ORDER_SEED)
    losses = []
    for epoch in range(1, EPOCHS + 1):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(y), device=device, generator=order).split(BATCH):
            loss = (model.network(x[idx]) - y[idx]).square().mean()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
            total += loss.detach() * len(idx)
        losses.append(float(total / len(y)))
        if epoch % 100 == 0:
            print(f'epoch {epoch}/{EPOCHS}: standardized training MSE {losses[-1]:.6g}', flush=True)
    del x, y
    model.eval().requires_grad_(False)
    require(np.isfinite(losses).all(), 'Non-finite training loss')
    vx, vy, held_draws, val_stats = dataset(output, groups['validation'])
    require(train_draws.isdisjoint(held_draws), 'Body RNG trajectories overlap between splits')
    validation = evaluate(model, vx, vy, device)
    require(all(np.isfinite(v['rmse_m']) for v in validation.values()), 'Non-finite held-out error')
    out = output / 'predictor.pt'
    torch.save(model.cpu().state_dict(), out)
    return dict(predictor_sha256=sha256(out), epoch=EPOCHS, train_standardized_mse=losses,
                validation=validation, body_draws={'train': train_stats, 'validation': val_stats},
                top3_train_displacement_variance_fraction=variance)


def run(args):
    start = time.monotonic()
    require(0 < args.lanes <= 64 and 1024 <= args.base_port <= 65536 - args.lanes, 'Invalid lanes or port')
    env = args.env.resolve(strict=True)
    pool = level_pool(POOL, [])  # Checks exact canonical 64 rows; no evaluation labels or results loaded.
    training = json.loads((HERE / 'factorial_protocol.json').read_text())['training']
    foundation = ROOT / training['foundation']
    require(sha256(foundation) == training['foundation_sha256'], 'Foundation checksum mismatch')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'
    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    require(device.type == 'cpu' or (device.type == 'cuda' and torch.cuda.is_available()), 'Unavailable fit device')
    output = fresh_directory(args.output)
    runtime = runtime_fingerprint(env)
    save_json(output / 'runtime.json', runtime)
    save_json(output / 'protocol.json', dict(version='body-world-joints-v2', env=str(env),
        runtime_sha256=runtime['env_runtime_sha256'], sources={p.name: sha256(p) for p in
            (Path(__file__), HERE / 'body_world.py', HERE / 'pretrain_dynamics.py', HERE / 'experiment.py',
             HERE / 'factorial_study.py')}, foundation=str(foundation), foundation_sha256=training['foundation_sha256'],
        pool=str(POOL), pool_sha256=sha256(POOL), rows_per_level=QUOTA, split_seed_base=SEED_BASE,
        seeds='One fresh Player per split/terrain. Unity + terrain = base + level, body = Unity + 1000, action = Unity + 2000.',
        collection='Frozen stochastic 243-D Stage 1 foundation; normalized 39-D command actually sent to Unity. '
                   'Terminal IDs cleared before decisions; 32-step roll-in per fresh Player. Equal rows per train level.',
        body_draws={key: [low, high] for key, low, high in zip(PARAM, LOW, HIGH)},
        raw_context=['log(friction_scale)', 'slope_degrees/15', 'damper_scale-1',
                     *[f'({k}-1)/0.25' for k in BODY[1:]]],
        target='48-D next minus current positions in metres: pelvis origin and all 15 true Joint.anchor markers '
               'in the episode-fixed right/normal/forward frame. Supplemental non-joint endpoints excluded.',
        fit='289 -> 128 ELU -> 128 ELU -> 48. Train-only input and displacement moments; standardized target MSE.',
        readout='Top 3 PCs of centered train displacements, sign fixed by largest loading. At zero command '
                'project actual prediction and actual minus all-seven-nominal prediction; divide by train PC std.',
        selection='Fixed final epoch; no PPO/evaluation-grid labels, no validation fitting or checkpoint selection.',
        model_seed=MODEL_SEED, order_seed=ORDER_SEED, epochs=EPOCHS, batch_size=BATCH, optimizer='Adam', lr=LR,
        lanes=args.lanes, base_port=args.base_port, device=str(device)))
    jobs = [(s, i, slope, friction) for s in QUOTA for i, (slope, friction) in enumerate(pool)]
    with ProcessPoolExecutor(args.lanes, mp_context=mp.get_context('spawn')) as workers:
        futures = [workers.submit(lane, i, args.lanes, env, output, args.base_port, foundation, jobs[i::args.lanes])
                   for i in range(args.lanes)]
        records = sorted((r for f in futures for r in f.result()), key=lambda r: (r['split'], r['level_id']))
    groups = {s: [r for r in records if r['split'] == s] for s in QUOTA}
    require(all([r['level_id'] for r in rows] == list(range(64)) and all(r['transitions'] == QUOTA[s] for r in rows)
                for s, rows in groups.items()), 'Incomplete or unbalanced split')
    require(all(r['points'] == records[0]['points'] for r in records), 'Joint target layout changed between Players')
    for key in ('unity_seed', 'dynamics_seed', 'action_seed'):
        require(len({r[key] for r in records}) == len(records), f'Non-independent {key}')
    save_json(output / 'dataset.json', dict(points=records[0]['points'], shards=records,
                                            collection_seconds=time.monotonic() - start))
    result = train(output, groups, device)
    save_json(output / 'report.json', dict(**result, protocol_sha256=sha256(output / 'protocol.json'),
              dataset_sha256=sha256(output / 'dataset.json'), total_seconds=time.monotonic() - start))
    print(json.dumps({'output': str(output), 'heldout_rmse_m': result['validation']['trained']['rmse_m'],
                      'persistence_rmse_m': result['validation']['persistence']['rmse_m']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-port', type=int, default=25300)
    parser.add_argument('--lanes', type=int, default=4)
    parser.add_argument('--device', help='Supervised fit device; default CUDA if available, else CPU')
    run(parser.parse_args())
