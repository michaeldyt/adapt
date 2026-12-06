#!/usr/bin/env python3
"""Collect train-pool-only Walker transitions, fit final-epoch dynamics and save its initialization."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiment import (HERE, ROOT, ROUTE, RouteReader, apply_reported_context, encoded_context,
                        fresh_directory, load_cells, load_checkpoint, make_policy, require,
                        runtime_fingerprint, save_json, sha256, strict_load, torch_setup)
from factorial_study import level_pool, physics
from walker_dynamics import MotionModel, PARTS, POSITION_INDICES

POOL = HERE / 'factorial_pool.tsv'
CHECKPOINT = ROOT / 'results/context-init/checkpoint.pt'
REFERENCE = ROOT / 'results/factorial-1m-v1'
LANES = 4
QUOTA = {'train': 1600, 'validation': 384}
SEED_BASE = {'train': 41000, 'validation': 51000}
MODEL_SEED, ORDER_SEED, DIAGNOSTIC_SEED = 72031, 72032, 72033
EPOCHS, BATCH, LR = 30, 1024, 0.001
ROLL_IN_STEPS = 32
POSITION = np.asarray(POSITION_INDICES)


class AlignedTransitions:
    """Join an executed action to the next decision by wire ID, within one player/reset only."""
    def __init__(self, quota):
        self.quota = quota
        self.size = self.actions_sent = 0
        self.rejected = Counter()
        self.episode = Counter()
        self.pending = {}
        self.arrays = dict(state=np.empty((quota, 249), np.float32),
                           action=np.empty((quota, 39), np.float32),
                           next_position_m=np.empty((quota, 45), np.float32),
                           agent_id=np.empty(quota, np.int64), episode=np.empty(quota, np.int64),
                           action_step=np.empty(quota, np.int32), next_step=np.empty(quota, np.int32))

    def observe(self, terminal_ids, interrupted, decision_ids, states, step):
        # Clear terminals first, even when the next episode requests a decision in the same message.
        for agent, truncation in zip(terminal_ids, interrupted):
            if self.pending.pop(agent, None) is not None:
                self.rejected['interrupted' if truncation else 'terminal'] += 1
            self.episode[agent] += 1
        for agent, following in zip(decision_ids, states):
            previous = self.pending.pop(agent, None)
            if previous is None:
                continue
            if self.size == self.quota:
                self.rejected['over_quota'] += 1
                continue
            state, action, action_step = previous
            i = self.size
            self.arrays['state'][i] = state
            self.arrays['action'][i] = action
            self.arrays['next_position_m'][i] = following[POSITION]
            self.arrays['agent_id'][i] = agent
            self.arrays['episode'][i] = self.episode[agent]
            self.arrays['action_step'][i] = action_step
            self.arrays['next_step'][i] = step
            self.size += 1

    def issued(self, agents, states, actions, step):
        require(actions.shape == (len(agents), 39) and np.isfinite(actions).all()
                and (np.abs(actions) <= 1).all(), 'Expected executed, normalized actuator commands')
        for agent, state, action in zip(agents, states, actions):
            require(agent not in self.pending, 'Unresolved action overwritten')
            self.pending[agent] = (state, action, step)
        self.actions_sent += len(agents)

    def finish(self):
        self.rejected['pending_at_close'] += len(self.pending)
        self.pending.clear()
        require(self.size == self.quota and self.actions_sent == self.size + sum(self.rejected.values()),
                'Incomplete or unaccounted action transitions')


def collect_shard(env_path, output, split, level, slope, friction, port, actor_state):
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    start = time.monotonic()
    directory = fresh_directory(output / 'data' / split / f'level-{level:02d}')
    route_path = directory / 'route.csv'
    seed = SEED_BASE[split] + level
    context = encoded_context('raw', friction, slope)
    params = EnvironmentParametersChannel()
    values = dict(**ROUTE, terrain_randomize=0., context_mode=1., terrain_seed=seed,
                  slope_degrees=slope, friction_scale=friction)
    for name, value in values.items():
        params.set_float_parameter(name, float(value))
    engine = EngineConfigurationChannel()
    engine.set_configuration_parameters(width=84, height=84, quality_level=5, time_scale=20,
                                        target_frame_rate=-1, capture_frame_rate=60)
    stats = StatsSideChannel()
    data = AlignedTransitions(QUOTA[split])
    steps = roll_in_actions = terminal_rows = interrupted_rows = 0
    # A new Unity process per (split, level); no pending actions/observations cross that boundary.
    environment = UnityEnvironment(file_name=str(env_path), base_port=port, worker_id=0,
        seed=seed, no_graphics=True, timeout_wait=120, side_channels=[params, engine, stats],
        log_folder=str(directory), additional_args=['-batchmode', '-nographics', '--route-csv', str(route_path)])
    try:
        environment.reset()
        names = list(environment.behavior_specs)
        require(len(names) == 1 and names[0].split('?')[0] == 'Walker', f'Unexpected behaviors: {names}')
        behavior = names[0]
        policy = make_policy(249, seed, False, environment.behavior_specs[behavior], method='none')
        strict_load(policy.actor, actor_state)
        policy.actor.eval().requires_grad_(False)
        torch.manual_seed(seed)  # Ignore policy-constructor RNG consumption.
        while data.size < data.quota:
            require(time.monotonic() - start < 1800, f'Collection stalled in {directory}')
            decision, terminal = environment.get_steps(behavior)
            states = decision.obs[0]
            apply_reported_context(states, context, None)  # Validate physical encoding before collecting.
            terminal_rows += len(terminal)
            interrupted_rows += int(terminal.interrupted.sum())
            data.observe(terminal.agent_id, terminal.interrupted, decision.agent_id, states, steps)
            if data.size == data.quota:
                break  # No new action is issued at the quota boundary.
            if len(decision):
                # Replace the behavior policy's input only; retain the unmodified physical observation.
                decision.obs[0] = states.copy()
                decision.obs[0][:, -6:] = 0
                with torch.inference_mode():
                    command = policy.get_action(decision).env_action
                environment.set_actions(behavior, command)
                if steps >= ROLL_IN_STEPS:
                    data.issued(decision.agent_id, states, command.continuous, steps)
                else:
                    roll_in_actions += len(decision)
            environment.step()
            stats.get_and_reset_stats()
            steps += 1
    finally:
        environment.close()

    data.finish()
    reader = RouteReader(route_path)
    reader.update()
    for row in reader.rows:
        if row['outcome'] != 'interrupted':
            physics(row, slope, friction, 1)
    require(any(r['outcome'] != 'interrupted' for r in reader.rows), 'No completed episode physics evidence')
    path = directory / 'transitions.npz'
    np.savez(path, **data.arrays)
    commands = data.arrays['action']
    episodes = np.stack([data.arrays['agent_id'], data.arrays['episode']], axis=1)
    return dict(split=split, level_id=level, slope_degrees=slope, friction_scale=friction,
                unity_seed=seed, policy_action_seed=seed, port=port, environment_parameters=values,
                data_file=str(path.relative_to(output)), sha256=sha256(path), bytes=path.stat().st_size,
                route_file=str(route_path.relative_to(output)), route_sha256=sha256(route_path),
                route_outcomes=dict(Counter(r['outcome'] for r in reader.rows)),
                contributing_episode_count=len(np.unique(episodes, axis=0)),
                env_steps=steps, roll_in_actions_excluded=roll_in_actions,
                terminal_events=terminal_rows, interrupted_events=interrupted_rows,
                actions_sent_after_roll_in=data.actions_sent, transitions=data.size,
                rejected=dict(data.rejected), accepted_action_min=float(commands.min()),
                accepted_action_max=float(commands.max()), accepted_action_std_by_actuator=commands.std(0).tolist(),
                accepted_action_saturated_fraction=float((np.abs(commands) == 1).mean()),
                wall_seconds=time.monotonic() - start)


def collect_lane(lane, jobs, env_path, output, port):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    allowed = sorted(os.sched_getaffinity(0))
    lane_cpus = allowed[lane * 8:(lane + 1) * 8] if len(allowed) >= LANES * 8 else allowed[lane::LANES]
    os.sched_setaffinity(0, lane_cpus or allowed)
    torch_setup('cpu', 0)
    actor_state = load_checkpoint(CHECKPOINT, torch)['Policy']
    reports = []
    for split, level, slope, friction in jobs:
        record = collect_shard(env_path, output, split, level, slope, friction, port, actor_state)
        reports.append(record)
        print(f'{split} level {level}: {record["transitions"]} accepted ({record["wall_seconds"]:.1f}s)', flush=True)
    return reports


def load_rows(output, record):
    path = output / record['data_file']
    require(sha256(path) == record['sha256'], f'Dataset changed: {path}')
    with np.load(path, allow_pickle=False) as arr:
        state, action = arr['state'], arr['action']
        delta = arr['next_position_m'] - state[:, POSITION]
    return tuple(torch.from_numpy(a) for a in (state, action, delta))


def fit_buffers(model, inputs, delta):
    """Population moments and centered PCA of *unstandardized metre targets*, training rows only."""
    # Compute moments on CPU in double; fit output remains a compact float32 state_dict.
    std, mean = torch.std_mean(inputs.double(), dim=0, unbiased=False)
    model.input_mean.copy_(mean)
    model.input_scale.copy_(torch.where(std < 1e-3, torch.ones_like(std), std))
    y = delta.double()
    std, mean = torch.std_mean(y, dim=0, unbiased=False)
    model.target_mean.copy_(mean)
    model.target_scale.copy_(std.clamp_min(1e-4))
    centered = y - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / len(y))
    axes = vectors[:, -3:].flip([1]).T.contiguous()
    # Eigenvector sign is arbitrary: choose largest-magnitude loading positive.
    axes *= axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
    model.axes.copy_(axes)
    model.pc_scale.copy_(values[-3:].flip([0]).clamp_min(1e-8).sqrt())


def fit_model(output, train, device):
    start = time.monotonic()
    torch_setup('cpu', MODEL_SEED)
    model = MotionModel()  # Always initialize on CPU, before optimizer creation.
    rows = [load_rows(output, record) for record in train]
    inputs = torch.cat([torch.cat((x[:, :245], u), 1) for x, u, _ in rows])
    y = torch.cat([delta for _, _, delta in rows])
    del rows
    fit_buffers(model, inputs, y)
    torch.save(model.state_dict(), output / 'random.pt')
    control = deepcopy(model).requires_grad_(False).eval().to(device)
    # Train exactly the network in forward(), avoiding redundant normalization each epoch.
    inputs = inputs.sub_(model.input_mean).div_(model.input_scale).to(device)
    y = y.sub_(model.target_mean).div_(model.target_scale).to(device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    order_rng = torch.Generator(device=device).manual_seed(ORDER_SEED)
    epochs, updates = [], 0
    for epoch in range(1, EPOCHS + 1):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(y), device=device, generator=order_rng).split(BATCH):
            pred = model.network(inputs[idx])
            loss = (pred - y[idx]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
            updates += 1
        epochs.append(dict(epoch=epoch, train_standardized_mse=float(total / len(y))))
    model.cpu().requires_grad_(False).eval()
    torch.save(model.state_dict(), output / 'trained.pt')
    return model.to(device), control, epochs, updates, time.monotonic() - start


@torch.no_grad()
def evaluate(output, records, pool, models, device):
    """Never used for stopping/selection. Change one input at a time, holding other inputs fixed."""
    rng = np.random.default_rng(DIAGNOSTIC_SEED)
    cycle = rng.permutation(len(pool))
    replacement = np.empty_like(cycle)
    replacement[cycle] = np.roll(cycle, 1)  # Balanced permutation with no fixed point.
    summaries = []
    totals = Counter()
    n = 0
    for record in records:
        x, u, y = (t.to(device) for t in load_rows(output, record))
        level = record['level_id']
        order = torch.from_numpy(rng.permutation(len(u))).to(device)
        shuffled_action = u[order]
        other = int(replacement[level])
        slope, friction = pool[other]
        changed_context = x.clone()
        changed_context[:, -6:] = x.new_tensor(encoded_context('raw', friction, slope))
        errors = {'persistence': y}  # No-change (zero displacement) prediction.
        for name, model in models.items():
            predicted = model(x, u)
            shuffled = model(x, shuffled_action)
            counterfactual = model(changed_context, u)
            errors.update({name: predicted - y, name + '_action_shuffled': shuffled - y,
                           name + '_terrain_permuted': counterfactual - y,
                           name + '_prediction_shift_action': shuffled - predicted,
                           name + '_prediction_shift_terrain': counterfactual - predicted})
        mse = {name: float(value.double().square().mean()) for name, value in errors.items()}
        for name, error in mse.items():
            totals[name] += error * len(y)
        n += len(y)
        summaries.append(dict(level_id=level, slope_degrees=record['slope_degrees'],
            friction_scale=record['friction_scale'], transitions=len(y), replacement_level_id=other,
            changed_action_rows=int((shuffled_action != u).any(dim=1).sum()),
            rmse_m={name: value**0.5 for name, value in mse.items()}))
    return dict(transitions=n, rmse_m={key: (value / n)**0.5 for key, value in totals.items()},
                per_level=summaries, prediction_shift_definition='RMS difference of changed vs original prediction, not target error',
                units='metres per coordinate per decision; pooled equally over all held-out rows and all 45 coordinates')


def run(args):
    start = time.monotonic()
    env = args.env.resolve()
    device = torch.device(args.device)
    require(device.type in ('cuda', 'cpu'), 'Expected CPU or CUDA training device')
    require(device.type != 'cuda' or torch.cuda.is_available(), f'CUDA unavailable: {device}')
    require(1024 <= args.base_port <= 65535 - LANES + 1, 'Invalid collection port range')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    pool = level_pool(POOL, load_cells(HERE / 'cells.json'))
    baseline = json.loads((REFERENCE / 'run-manifest.json').read_text())
    locked = json.loads((REFERENCE / 'snapshot/factorial_protocol.json').read_text())['training']
    runtime = runtime_fingerprint(env)
    require(runtime['env_runtime_sha256'] == baseline['runtime_sha256'], 'Player differs from completed 1M baseline')
    require(sha256(POOL) == sha256(REFERENCE / 'snapshot/factorial_pool.tsv'), 'Training pool changed')
    foundation = ROOT / locked['foundation']
    foundation_hash, checkpoint_hash = sha256(foundation), sha256(CHECKPOINT)
    require(foundation_hash == locked['foundation_sha256'] and checkpoint_hash == locked['migrations']['context-init'],
            'Behavior checkpoint differs from baseline')
    output = fresh_directory(args.output)
    save_json(output / 'runtime.json', runtime)
    protocol = dict(version='walker-motion-v1', argv=sys.argv, python=sys.version, torch=str(torch.__version__),
        numpy=np.__version__, env=str(env), env_runtime_sha256=runtime['env_runtime_sha256'],
        pool=str(POOL), pool_sha256=sha256(POOL), checkpoint=str(CHECKPOINT), checkpoint_sha256=checkpoint_hash,
        foundation=str(foundation), foundation_sha256=foundation_hash,
        sources={p.name: sha256(p) for p in (Path(__file__), HERE / 'walker_dynamics.py', HERE / 'experiment.py',
                                             HERE / 'factorial_study.py')},
        split='Separate freshly launched player and stochastic action RNG per (split, level); identical finite training pool, disjoint episode trajectories. No evaluation-grid trajectories.',
        quota_by_level=QUOTA, levels=len(pool), unity_and_action_seed_bases=SEED_BASE,
        seed_rule='seed base + level ID', collection_lanes=LANES, base_port=args.base_port,
        collection='Frozen stochastic migrated foundation CPU; Unity context_mode=1, zero six slots for behavior actor only; 32 env.step roll-in; first N eligible transitions in wire order.',
        action='39 executed normalized actuator commands from env_action (clamp Gaussian to [-3,3], divide by 3)',
        observation='raw 243 task/body fields + log(friction scale), slope degrees/15; ignore 4 pad fields',
        target='next decision minus current hip-relative positions, expressed in the respective orientation-cube frames. Not global translation or velocity.',
        target_parts=list(PARTS[1:]), target_position_indices=list(POSITION_INDICES), coordinate_order='XYZ', units='metres',
        alignment='Only next decision of same wire ID, terminals/interruptions removed first. Shards store raw state, command, next positions, wire ID/episode ordinal and both env step indices.',
        architecture='284 -> 128 ELU -> 128 ELU -> 45; PyTorch Linear default initialization; minimize per-coordinate standardized displacement MSE',
        statistics='train only: population means/std; input std <1e-3 replaced with 1, target std floor 1e-4 m; top 3 axes of centered raw displacement population covariance, scale sqrt(eigenvalue), floor 1e-4 m',
        ppo_query='zero 39-command on current observed and nominal context at identical body state; [P*d_actual/s, P*(d_actual-d_nominal)/s], no centering of query or added history',
        model_seed=MODEL_SEED, minibatch_order_seed=ORDER_SEED, diagnostic_seed=DIAGNOSTIC_SEED,
        diagnostic='permute executed actions within each validation level; derange terrain IDs across levels preserving actual same state/action; report error and RMS change in prediction. Not a causal terrain-effect estimate.',
        schedule=dict(optimizer='Adam', learning_rate=LR, batch_size=BATCH, epochs=EPOCHS,
                      selection='fixed final epoch; no held-out metric used for selection'),
        device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
    save_json(output / 'protocol.json', protocol)
    jobs = [(split, i, slope, friction) for split in QUOTA for i, (slope, friction) in enumerate(pool)]
    started_collection = time.monotonic()
    with ProcessPoolExecutor(LANES, mp_context=mp.get_context('spawn')) as executor:
        futures = [executor.submit(collect_lane, lane, jobs[lane::LANES], env, output, args.base_port + lane)
                   for lane in range(LANES)]
        shards = sorted((r for f in futures for r in f.result()), key=lambda r: (r['split'], r['level_id']))
    collection_time = time.monotonic() - started_collection
    by_split = {split: [s for s in shards if s['split'] == split] for split in QUOTA}
    counts = {split: sum(s['transitions'] for s in rows) for split, rows in by_split.items()}
    require(all([s['level_id'] for s in rows] == list(range(64)) and
                all(s['transitions'] == QUOTA[split] for s in rows) for split, rows in by_split.items()),
            'Unbalanced or incomplete collection')
    save_json(output / 'dataset.json', dict(counts=counts, shards=shards, collection_wall_seconds=collection_time))
    trained, random, epochs, updates, training_time = fit_model(output, by_split['train'], device)
    started_eval = time.monotonic()
    validation = evaluate(output, by_split['validation'], pool, {'trained': trained, 'random': random}, device)
    report = dict(protocol_sha256=sha256(output / 'protocol.json'), dataset_sha256=sha256(output / 'dataset.json'),
        trained_sha256=sha256(output / 'trained.pt'), random_sha256=sha256(output / 'random.pt'),
        counts=counts, validation=validation, epoch_history=epochs,
        learned_parameter_count=sum(p.numel() for p in trained.parameters()),
        budget=dict(epochs=EPOCHS, batch_size=BATCH, updates=updates, training_examples_seen=EPOCHS * counts['train'],
                    collection_wall_seconds=collection_time, training_wall_seconds=training_time,
                    validation_wall_seconds=time.monotonic() - started_eval, total_wall_seconds=time.monotonic() - start))
    save_json(output / 'report.json', report)
    print(json.dumps(dict(output=str(output), validation_rmse_m=validation['rmse_m'], budget=report['budget'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--base-port', type=int, default=22700)
    run(parser.parse_args())
