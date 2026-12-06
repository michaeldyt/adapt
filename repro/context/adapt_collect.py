"""Persistent, on-policy Walker collection from the private body-joint-labels-v2 Player."""
from pathlib import Path
from typing import NamedTuple

import numpy as np
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

from body_study import COLS, KEYS
from body_world_pretrain import markers
from experiment import ROUTE, RouteReader, require, sha256
from factorial_study import physics

# Assembly and coordinate order used by results/body-world-joints-v2/{runtime,dataset}.json.
GAME_DLL = '46c738035f0a999e3f8e8c34f423b9d86bfac30fbb171762467c8222a89fe0ff'
LAYOUT = '42b1714c618efd9e8afccb0a9c890a07a75e2ecbe1be4b5440b317e1bb0a0601'
AGENTS = 10


class Pending(NamedTuple):
    obs: np.ndarray
    position: np.ndarray
    raw_action: np.ndarray
    action: np.ndarray
    logp: float
    value: float
    rollout: int


class Collector:
    def __init__(self, env: Path, out: Path, port: int, seed: int, cell: dict):
        env, out = Path(env).resolve(strict=True), Path(out).resolve()
        require(sha256(env.parent / (env.stem + '_Data/Managed/Assembly-CSharp.dll')) == GAME_DLL,
                'Expected the body-joint-labels-v2 game assembly')
        out.mkdir(parents=True, exist_ok=True)
        route, layout = out / 'route.csv', out / 'markers.tsv'
        require(not route.exists() and not layout.exists(), f'Collection files already exist: {out}')
        self.slope, self.friction = cell['slope'], cell['friction']
        self.body = np.asarray(cell['body'], dtype=np.float64)
        require(self.body.shape == (len(KEYS),), 'Expected damper and four ordered limb masses')
        self.context = np.array([np.log(self.friction), self.slope / 15, self.body[0] - 1,
                                 *((self.body[1:] - 1) / .25)], dtype=np.float32)
        params, engine, self.stats = EnvironmentParametersChannel(), EngineConfigurationChannel(), StatsSideChannel()
        values = dict(**ROUTE, terrain_randomize=0., context_mode=1., slope_degrees=self.slope,
                      friction_scale=self.friction, terrain_seed=seed, walker_dynamics_seed=seed)
        values.update(zip(KEYS, self.body))
        for k, v in values.items():
            params.set_float_parameter(k, float(v))
        engine.set_configuration_parameters(width=84, height=84, quality_level=5, time_scale=20,
                                            target_frame_rate=-1, capture_frame_rate=60)
        self.reader = RouteReader(route)
        self.route_agents = set()
        self.issued = self.completed = self.rollout_index = 0
        self.pending: dict[int, Pending] = {}
        self.sim = UnityEnvironment(file_name=str(env), base_port=port, seed=seed, no_graphics=True,
                                    timeout_wait=120, side_channels=[params, engine, self.stats],
                                    log_folder=str(out), additional_args=['-batchmode', '-nographics',
                                    '--route-csv', str(route), '--joint-layout', str(layout)])
        try:
            self.sim.reset()
            self.behavior, = self.sim.behavior_specs
            require(self.behavior.split('?')[0] == 'Walker', f'Unexpected behavior {self.behavior}')
            roster, self.selected = markers(layout, self.sim.behavior_specs[self.behavior])
            require(sha256(layout) == LAYOUT, 'Marker identities/order differ from the source predictor')
            self.marker_count = len(roster)
            self._receive({}, 0)  # Initial observations only; no actions have been issued.
        except BaseException:
            self.sim.close()
            raise

    def _audit_routes(self):
        start = len(self.reader.rows)
        self.reader.update()
        for row in self.reader.rows[start:]:
            if row['outcome'] == 'interrupted':  # Includes the Unity startup/reset episode.
                continue
            physics(row, self.slope, self.friction, 1)
            require(all(abs(float(row[k]) - v) < 1e-4 for k, v in zip(COLS, self.body)) and
                    abs(float(row['total_mass']) - 109) < .002, 'Incorrect applied target body physics')
            a = int(row['agent'])  # Stable Walker area index, not necessarily the ML-Agents wire ID.
            require(0 <= a < AGENTS, f'Unexpected route agent {a}')
            self.route_agents.add(a)
        if self.completed >= 2048:
            require(len(self.route_agents) == AGENTS, 'Missing applied-physics evidence for a Walker')

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None
            self._audit_routes()

    def _receive(self, batch, size):
        """Consume completions exactly once; leave new decision requests waiting for an action."""
        dec, term = self.sim.get_steps(self.behavior)
        # A terminal and a new decision for the same ID can arrive in the very same message.
        for is_terminal, steps in ((True, term), (False, dec)):
            wire = steps.obs[0]
            require(np.isfinite(wire).all(), 'Nonfinite Unity observation')
            if not is_terminal:
                # Owned policy-only matrix: learner.act cannot see even the backing marker storage.
                obs = wire[:, :250].copy(order='C')
                require(np.allclose(obs[:, 243:], self.context, rtol=0, atol=1e-5),
                        'Unity decision context does not match the fixed physical target')
                xyz = wire[:, 250:].reshape(len(steps), self.marker_count, 3)
                pos = xyz[:, self.selected, :].reshape(len(steps), 48)
                self.decisions = (steps.agent_id, obs, pos)
            for i, a in enumerate(steps.agent_id):
                prev = self.pending.pop(int(a), None)
                if prev is None:  # First request after reset, or an episode ending before its first action.
                    continue
                following = wire[i, :250] if is_terminal else obs[i]
                require(np.array_equal(prev.obs[243:], following[243:]), 'Context changed during an action')
                batch['obs'][size], batch['next_obs'][size] = prev.obs, following
                batch['raw_action'][size], batch['action'][size] = prev.raw_action, prev.action
                batch['logp'][size], batch['value'][size] = prev.logp, prev.value
                reward = steps.reward[i]
                require(np.isfinite(reward), 'Nonfinite Unity reward')
                batch['reward'][size], batch['agent'][size] = reward, a
                batch['done'][size] = is_terminal
                batch['interrupted'][size] = is_terminal and steps.interrupted[i]
                batch['straddled'][size] = prev.rollout != self.rollout_index
                batch['label_valid'][size] = not is_terminal
                if is_terminal:
                    # Keep all rewards/boundaries, never use a terminal/reset marker for supervision.
                    batch['displacement'][size].fill(0)
                else:
                    np.subtract(pos[i], prev.position, out=batch['displacement'][size])
                size += 1
                self.completed += 1
        require(self.completed + len(self.pending) == self.issued, 'Lost or duplicated action completion')
        return size

    def _issue(self, learner):
        ids, obs, pos = self.decisions
        if not len(ids):
            return
        raw, action, logp, value = learner.act(obs)
        n = len(ids)
        require(raw.shape == action.shape == (n, 39) and logp.shape == value.shape == (n,) and
                all(np.isfinite(x).all() for x in (raw, action, logp, value)) and
                (np.abs(action) <= 1).all(), 'Invalid policy samples or executed actions')
        command = ActionTuple(continuous=action)
        self.sim.set_actions(self.behavior, command)
        for i, agent in enumerate(ids):
            a = int(agent)
            require(a not in self.pending, 'Duplicate outstanding Walker action')
            self.pending[a] = Pending(obs[i], pos[i], raw[i], command.continuous[i], logp[i], value[i],
                                      self.rollout_index)
        self.issued += n
        require(len(self.pending) <= AGENTS, 'More than ten outstanding Walker actions')

    def rollout(self, learner, budget: int) -> dict[str, np.ndarray]:
        """Return whole event batches (budget through budget+9), in arrival order per agent.

        Do not sample the queued next decisions until the caller has updated its policy.
        If an asynchronous agent really must cross an update, retain its actual behavior
        logp/value and flag that row as straddled when its response arrives.
        """
        require(budget > 0, 'Rollout budget must be positive')
        cap = budget + AGENTS - 1
        batch = {k: np.empty((cap, width), np.float32) for k, width in
                 (('obs', 250), ('next_obs', 250), ('raw_action', 39), ('action', 39), ('displacement', 48))}
        batch.update({k: np.empty(cap, np.float32) for k in ('reward', 'logp', 'value')})
        batch.update({k: np.empty(cap, np.bool_) for k in ('done', 'interrupted', 'label_valid', 'straddled')})
        batch['agent'] = np.empty(cap, np.int32)
        self.rollout_index += 1
        start = self.completed
        size = 0
        while True:
            self._issue(learner)
            self.sim.step()
            self.stats.get_and_reset_stats()
            size = self._receive(batch, size)
            if size >= budget:
                # Drain a terminal-only message without issuing actions. If decisions are waiting,
                # continue toward a clean cut only if all resulting completions fit in this batch.
                if not self.pending or size + len(self.pending) + len(self.decisions[0]) > cap:
                    break
        require(self.completed == start + size, 'Incorrect completed rollout count')
        self._audit_routes()
        return {k: v[:size] for k, v in batch.items()}
