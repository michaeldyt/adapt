"""Training-grid construction, subprocess control and physical audits for the study workers."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import yaml

from experiment import METHODS, OUTCOMES, require, save_json, validate_route_row

PLR = {'plr', 'plr-sharp'}
CANCEL = threading.Event()
ACTIVE = set()
LOCK = threading.RLock()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_yaml(path, data):
    with path.open('x') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def level_pool(path, cells):
    with path.open() as f:
        rows = [(int(i), float(s), float(mu)) for i, s, mu in csv.reader(f, delimiter='\t')]
    expected = [(i, -7 + 2 * (i // 8), (65 + 10 * (i % 8)) / 100) for i in range(64)]
    require(rows == expected, 'Not the locked slope-major 8x8 center grid')
    pool = [(s, mu) for _, s, mu in rows]
    require(set(pool).isdisjoint((c['slope_degrees'], c['friction_scale']) for c in cells),
            'Training pool overlaps evaluation grid')
    require(Counter(quadrant(*p) for p in pool) == {i: 16 for i in range(4)}, 'Unbalanced pool')
    return pool


def quadrant(slope, friction):
    return 2 * (slope >= 0) + (friction >= 1)


def placement(lane, lanes):
    """One trainer/Player per lane. At eight lanes split each GPU's CPU block in two."""
    gpu = lane % 4
    width = 4 if lanes == 8 else 8
    start = 8 * gpu + width * (lane // 4)
    return gpu, f'{start}-{start+width-1}'


def step(checkpoint):
    return int(checkpoint['global_step']['_GlobalSteps__global_step'])


def terminate(proc):
    # The wrapper, trainer and Player share a session. Kill any children left by a failed wrapper.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def cancel(signum, frame):
    CANCEL.set()
    with LOCK:
        for proc in list(ACTIVE):
            terminate(proc)
    raise SystemExit(128 + signum)


def execute(job, directory, command, timeout, feedback=False):
    lane = job['lane']
    gpu = job.get('gpu', lane)
    cpus = job.get('cpus', f'{8*lane}-{8*lane+7}')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    device = str(gpu) if visible is None else visible.split(',')[gpu].strip()
    env = os.environ.copy()
    env.pop('WALKER_FACTORIAL_PLR_DIR', None)
    env.pop('WALKER_PLR_DIR', None)
    overrides = dict(CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                     OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    if feedback:
        overrides['WALKER_FACTORIAL_PLR_DIR'] = str(directory / 'sampler')
    env.update(overrides)
    argv = ['taskset', '-c', cpus, 'xvfb-run', '-a', *map(str, command)]
    save_json(directory / 'command.json', dict(argv=argv, env=overrides, cwd=str(directory), timeout=timeout))
    start = time.monotonic()
    with (directory / 'process.log').open('x') as log:
        with LOCK:
            require(not CANCEL.is_set(), 'Study interrupted')
            proc = subprocess.Popen(argv, env=env, cwd=directory, start_new_session=True,
                                    stdout=log, stderr=subprocess.STDOUT)
            ACTIVE.add(proc)
        try:
            code = proc.wait(timeout=timeout)
        finally:
            terminate(proc)
            with LOCK:
                ACTIVE.discard(proc)
    save_json(directory / 'exit.json', dict(code=code, seconds=time.monotonic()-start))
    require(code == 0, f'Command exited {code}; see {directory / "process.log"}')


def csv_rows(path, header=None):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames is not None and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f'Invalid CSV header: {path}')
        if header:
            require(reader.fieldnames == header.split(','), f'Unexpected columns: {path}')
        for row in reader:
            require(None not in row and None not in row.values(), f'Incomplete CSV: {path}')
            yield row


def physics(row, slope, mu, mode):
    validate_route_row(row)
    angle = math.radians(slope)
    values = dict(slope_degrees=slope, friction_scale=mu, context_mode=mode, target_distance=6,
                  target_speed=2, friction_control=0, slope_control=0, ground_static_friction=.6*mu,
                  ground_dynamic_friction=.6*mu, body_friction=.6*mu, ground_normal_x=0,
                  ground_normal_y=math.cos(angle), ground_normal_z=-math.sin(angle))
    require(row['friction_combine'] == 'Average' and all(abs(float(row[k])-v) <= .00011
            for k, v in values.items()), f'Route physics differs from {slope}, {mu}, mode {mode}: {row}')


def score_audit(directory, draws, outcomes, sampler):
    # Wire IDs need not equal stable terrain agent IDs. Join by the globally unique draw;
    # check the order and one-to-one level mapping of *every* first-action queue.
    queued, queues = set(), []
    for path in sorted(directory.glob('agent-*.csv')):
        int(path.stem.removeprefix('agent-'))
        entries = []
        with path.open() as stream:
            for draw_text, level_text in csv.reader(stream):
                draw, level = int(draw_text), int(level_text)
                require(draw in draws and draws[draw][1] == level and draw not in queued and
                        (not entries or (draw > entries[-1] and draws[draw][0] == draws[entries[-1]][0])),
                        f'Invalid draw mapping: {path}:{draw}')
                entries.append(draw)
                queued.add(draw)
        require(bool(entries), f'Empty wire queue: {path}')
        queues.append(entries)
    if sampler not in PLR:
        require(not queues and not any((directory / p).exists() for p in ('score-audit.csv', 'scores.json'))
                and all(v[2] == 0 for v in draws.values()), 'Unexpected PLR feedback')
        return dict(score_updates=0, priority_draws=0)
    audit, scored = [], {}
    levels = [0.] * 64
    with (directory / 'score-audit.csv').open() as f:
        for index, (update, draw, level, score) in enumerate(csv.reader(f), 1):
            draw, level, score = int(draw), int(level), float(score)
            require(int(update) == index and draw in queued and draws[draw][1] == level
                    and draw not in scored and outcomes.get(draw) in OUTCOMES
                    and math.isfinite(score) and score >= 0, f'Invalid score update {index} for draw {draw}')
            scored[draw] = index
            audit.append((draw, level, score))
            levels[level] = score
    require(read_json(directory / 'scores.json') == dict(updates=len(audit), scores=levels),
            'Final score snapshot differs from update history')
    # No scored trajectory may skip a previous complete/action-bearing episode on its wire.
    # A suffix may legitimately be waiting in the subprocess queues when the budget stops.
    for entries in queues:
        unscored = False
        previous_update = 0
        for draw in entries:
            if draw in scored:
                require(not unscored and scored[draw] > previous_update, f'Gap or reordering in PPO mapping: {draw}')
                previous_update = scored[draw]
            elif outcomes.get(draw) != 'interrupted':
                unscored = True
    # Reconstruct each draw from the scores consumed by Unity, not scores merely sent
    # to the player. Include draw staleness when computing the selected level's probability.
    levels = [0.] * 64
    last = [0] * 64
    seen, informed, nonuniform, selected_p = 0, 0, 0, 0.
    exponent = 10 if sampler == 'plr-sharp' else 1
    for draw, (_, level, updates) in draws.items():
        require(seen <= updates <= len(audit), f'Draw {draw}: invalid score revision {updates}')
        if updates != seen:
            for source_draw, k, score in audit[seen:updates]:
                require(source_draw < draw, 'A draw used future PPO feedback')
                levels[k] = score
            ordered = sorted(levels, reverse=True)
            ranks = {v: i + 1 for i, v in reversed(list(enumerate(ordered)))}
            weights = [ranks[v] ** -exponent for v in levels]
            weight_sum = sum(weights)
            seen = updates
        if updates:
            require(draw > 64, 'Priority sampling during forced warmup')
            ages = [draw-1 - x for x in last]
            selected_p += .9 * weights[level]/weight_sum + .1 * ages[level]/sum(ages)
            informed += 1
            nonuniform += max(levels) > min(levels)
        last[level] = draw-1
    require(nonuniform > 0 and len(scored) > 0 and seen > 0, 'No nonuniform PPO priorities consumed')
    return dict(score_updates=len(audit), priority_draws=informed, distinct_score_draws=nonuniform,
                final_consumed_revision=seen, mean_selected_probability=selected_p/informed,
                wire_queues=len(queues), first_action_draws=len(queued), scored_draws=len(scored),
                action_draws_completed_unscored=sum(d in outcomes and outcomes[d] in OUTCOMES
                                                    for d in queued.difference(scored)),
                completed_without_action=sum(d not in queued and o in OUTCOMES for d, o in outcomes.items()))


def training_audit(directory, job, pool):
    shared = directory / 'sampler'
    draws, outcomes = {}, {}
    counts = [0] * 64
    last_by_agent = {}
    for i, row in enumerate(csv_rows(shared / 'draws.csv', 'draw,agent,level,slope,friction,score_updates'), 1):
        d, a, k, u = (int(row[f]) for f in ('draw', 'agent', 'level', 'score_updates'))
        require(d == i and a >= 0 and 0 <= k < 64 and u >= 0, f'Bad draw row: {row}')
        s, mu = pool[k]
        require(abs(s-float(row['slope'])) < 1e-5 and abs(mu-float(row['friction'])) < 1e-5, 'Wrong pool physics')
        if job['sampler'] != 'uniform' and d <= 64:
            require(k == d-1, f'Wrong adaptive warmup at draw {d}')
        draws[d] = (a, k, u)
        counts[k] += 1
        last_by_agent[a] = d
    require(all(counts), f'Less than 64 levels covered: {counts}')
    rfile = directory / 'route.csv'
    ended = csv_rows(shared / 'outcomes.csv', 'draw,agent,level,outcome')
    routes = csv_rows(rfile)
    from itertools import zip_longest
    agent_episode = Counter()
    for result, route in zip_longest(ended, routes):
        require(result is not None and route is not None, 'Unmatched route/outcome rows')
        draw, agent, level = (int(result[k]) for k in ('draw', 'agent', 'level'))
        require(draw in draws and draw not in outcomes and draws[draw][:2] == (agent, level)
                and int(route['agent']) == agent and result['outcome'] == route['outcome'],
                f'Outcome/route/draw mismatch: {result}')
        agent_episode[agent] += 1
        require(int(route['episode']) == agent_episode[agent], 'Missing or duplicate training episode')
        physics(route, *pool[level], METHODS[job['method']])
        outcomes[draw] = route['outcome']
    require(outcomes and (draws.keys()-outcomes.keys()) <= set(last_by_agent.values()),
            'Missing nonterminal training outcome')
    q_counts = [sum(n for n, p in zip(counts, pool) if quadrant(*p) == q) for q in range(4)]
    return dict(draws=len(draws), outcomes=len(outcomes), outcome_counts=dict(Counter(outcomes.values())),
                open_at_shutdown=len(draws)-len(outcomes), coverage=64, level_counts=counts,
                quadrant_counts=q_counts, **score_audit(shared, draws, outcomes, job['sampler']))


def subset(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and subset(actual[k], v) for k, v in expected.items())
    return actual == expected
