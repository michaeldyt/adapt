"""On-policy adaptation of a trained body actor and its independent extrinsic critic.

State normalizers (the first 243 coordinates) and WM input/output calibrations
are fixed at their source-checkpoint values in every arm. No target statistics
are fitted except the usual per-rollout PPO advantage mean and standard deviation.
"""
from __future__ import annotations

from math import ceil
from pathlib import Path

import numpy as np
import torch
from mlagents.trainers.torch_entities.agent_action import AgentAction

from body_latent_fit import LatentDynamics
from body_policy import LATENT_POS, WIDTH, make_body_critic, make_body_policy
from dynamics_policy import shared_predictor_state
from experiment import require, strict_load, torch_setup

GAMMA, LAMBDA = 0.995, 0.95
CLIP, VALUE_COEF, ENTROPY_COEF = 0.2, 0.5, 0.005
PPO_LR, AUX_LR, MAX_GRAD_NORM = 1e-4, 1e-4, 0.5
PPO_EPOCHS, MINIBATCH = 3, 256


def _minibatches(n, generator):
    # Balance the last few excess decisions across batches instead of giving a
    # lone sample the same Adam update weight as a full batch.
    return torch.randperm(n, generator=generator).tensor_split(ceil(n / MINIBATCH))


def _gae(reward, value, next_value, done, interrupted, agent):
    """Rows are chronological *within* each agent, not a single trajectory."""
    # Truncations have a terminal observation and bootstrap; *both* kinds of
    # terminal cut the trace before the reset. An open rollout end similarly
    # bootstraps through next_value, but has no following advantage in carry.
    delta = reward + GAMMA * np.where(done & ~interrupted, 0., next_value) - value
    advantage = np.empty_like(delta)
    carry = {}
    for i in range(len(delta) - 1, -1, -1):
        a = agent[i]
        advantage[i] = delta[i] + (0. if done[i] else GAMMA * LAMBDA * carry.get(a, 0.))
        carry[a] = advantage[i]
    return advantage


def _step(loss, optimizer, params):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite adaptation loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM, error_if_nonfinite=True)
    optimizer.step()
    return norm.item()


class Learner:
    """`method` names the source body architecture; supply `aux` only for online WM."""

    def __init__(self, method: str, checkpoint: Path, seed: int, aux: Path | None):
        torch_setup('cpu', seed)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.policy = make_body_policy(method, seed=seed)
        self.critic = make_body_critic(self.policy)
        actor = self.policy.actor
        strict_load(actor, state['Policy'])
        strict_load(self.critic, state['Optimizer:critic'])
        self.policy.set_step(0)  # Target transitions, not the source training step.
        self.encoder = actor.network_body.processors[0].predictor
        if self.encoder is not None:
            shared_predictor_state(state)
        self.ppo_params = [p for module in (actor, self.critic) for p in module.parameters() if p.requires_grad]
        self.ppo = torch.optim.Adam(self.ppo_params, lr=PPO_LR)
        self.aux_opt = None
        if aux is not None:
            require(method == LATENT_POS, 'Position decoder requires its source position-latent checkpoint')
            bundle = torch.load(aux, map_location='cpu', weights_only=True)
            # The untouched source network scores the same new rows as the
            # adapted encoder before training. Both use one fixed decoder.
            model = LatentDynamics()
            self.source_network = model.encoder.network.requires_grad_(False).eval()
            strict_load(self.source_network, self.encoder.network.state_dict())
            self.torso = model.torso.requires_grad_(False).eval()
            self.position = model.position.requires_grad_(False).eval()
            strict_load(self.torso, bundle['torso'])
            strict_load(self.position, bundle['position'])
            self.action_mean, self.action_scale = self._moments(bundle, 'action', 39)
            self.target_mean, self.target_scale = self._moments(bundle, 'target', 48)
            self.aux_params = list(self.encoder.network.parameters())
            self.aux_opt = torch.optim.Adam(self.aux_params, lr=AUX_LR)
        # Construction varies by arm; start the same rollout random stream
        # after loading. Aux shuffles do not advance action or PPO shuffle RNGs.
        torch.manual_seed(seed)
        self.ppo_order = torch.Generator().manual_seed(seed + 1)
        self.aux_order = torch.Generator().manual_seed(seed + 2)

    @staticmethod
    def _moments(bundle, name, width):
        mean, scale = bundle[name + '_mean'], bundle[name + '_scale']
        require(mean.shape == scale.shape == (width,) and mean.dtype == scale.dtype == torch.float32
                and mean.isfinite().all() and scale.isfinite().all() and (scale > 0).all(),
                f'Invalid source {name} moments')
        return mean, scale

    def _values(self, obs):
        values, _ = self.critic.critic_pass([obs])
        return values['extrinsic']

    @torch.no_grad()
    def act(self, obs: np.ndarray):
        require(obs.ndim == 2 and obs.shape[1] == WIDTH and obs.dtype == np.float32,
                'Expected real float32 250-D policy observations only')
        x = torch.from_numpy(obs)
        action, stats, _ = self.policy.actor.get_action_and_stats([x])
        # get_action_and_stats constructs the actual ML-Agents env command:
        # clamp(raw Gaussian sample, -3, 3) / 3. Only raw has a Gaussian logp.
        out = (action.continuous_tensor.numpy(), stats['env_action'].continuous,
               stats['log_probs'].continuous_tensor.sum(-1).numpy(), self._values(x).numpy())
        if not all(np.isfinite(v).all() for v in out):
            raise FloatingPointError('Nonfinite policy action, log probability or value')
        return out

    def _losses(self, obs, raw_action, old_logp, old_value, advantage, returns):
        stats = self.policy.actor.get_stats([obs], AgentAction(raw_action, None))
        log_ratio = stats['log_probs'].continuous_tensor.sum(-1) - old_logp
        ratio = log_ratio.exp()
        policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
        value = self._values(obs)
        clipped = old_value + (value - old_value).clamp(-CLIP, CLIP)
        value_loss = torch.maximum((value - returns).square(), (clipped - returns).square()).mean()
        entropy = stats['entropy'].mean()
        approx_kl = ((ratio - 1) - log_ratio).detach().mean()
        clip_fraction = ((ratio - 1).abs() > CLIP).float().mean()
        return policy_loss, value_loss, entropy, approx_kl, clip_fraction

    @torch.no_grad()
    def _snapshot(self, data, when):
        names = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction')
        return {f'ppo_{name}_{when}': val.item() for name, val in zip(names, self._losses(*data))}

    def _fit_position(self, obs, action, labels):
        # z is the *uncalibrated* source latent, not encoder.features(obs),
        # which applies the separate PPO readout calibration.
        x = (obs - self.encoder.input_mean) / self.encoder.input_scale
        u = (action - self.action_mean) / self.action_scale
        y = (labels - self.target_mean) / self.target_scale

        def mse(s, a, target, network=self.encoder.network):
            z = network(s)
            prediction = self.position(self.torso(torch.cat((z, a), dim=-1)))
            return (prediction - target).square().mean()

        with torch.no_grad():
            source = mse(x, u, y, self.source_network).item()
            before = mse(x, u, y).item()
        self.encoder.network.requires_grad_(True)
        try:
            steps = 0
            for idx in _minibatches(len(x), self.aux_order):
                _step(mse(x[idx], u[idx], y[idx]), self.aux_opt, self.aux_params)
                steps += 1
        finally:
            self.encoder.network.requires_grad_(False)
            self.aux_opt.zero_grad(set_to_none=True)
        # Independent critic readout now consumes the identical updated latent;
        # never copy unrelated critic weights or refit any calibration buffer.
        critic_encoder = self.critic.network_body.processors[0].predictor
        critic_encoder.network.load_state_dict(self.encoder.network.state_dict())
        with torch.no_grad():
            after = mse(x, u, y).item()
        return dict(wm_labels=len(y), aux_updates=steps, aux_sample_uses=len(y),
                    wm_mse_source=source, wm_mse_pre=before, wm_mse_post=after)

    def update(self, batch: dict) -> dict:
        n = len(batch['reward'])
        require(n > 0, 'Empty rollout')
        arrays = {}
        for key, tail in [('obs', (WIDTH,)), ('next_obs', (WIDTH,)), ('raw_action', (39,)),
                          ('action', (39,)), ('value', ()), ('logp', ()), ('reward', ())]:
            a = np.asarray(batch[key], dtype=np.float32)
            require(a.shape == (n,) + tail and np.isfinite(a).all(), f'Bad rollout {key}')
            arrays[key] = a
        done, interrupted, valid = (np.asarray(batch[k], dtype=bool) for k in ('done', 'interrupted', 'label_valid'))
        agent = np.asarray(batch['agent'])
        require(done.shape == interrupted.shape == valid.shape == agent.shape == (n,)
                and not (interrupted & ~done).any(), 'Invalid rollout boundaries')
        labels = np.asarray(batch['displacement'], dtype=np.float32)
        require(labels.shape == (n, 48), 'Wrong displacement label shape')
        if self.aux_opt is not None:
            require(np.isfinite(labels[valid]).all(), 'Nonfinite valid displacement')

        with torch.no_grad():
            next_value = self._values(torch.from_numpy(arrays['next_obs'])).numpy()
        advantage = _gae(arrays['reward'], arrays['value'], next_value, done, interrupted, agent)
        returns = torch.from_numpy(advantage + arrays['value'])
        adv = torch.from_numpy(advantage)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        obs = torch.from_numpy(arrays['obs'])
        data = (obs, torch.from_numpy(arrays['raw_action']), torch.from_numpy(arrays['logp']),
                torch.from_numpy(arrays['value']), adv, returns)
        metrics = self._snapshot(data, 'pre')
        steps = 0
        grad_norm = 0.
        for _ in range(PPO_EPOCHS):
            for idx in _minibatches(n, self.ppo_order):
                policy_loss, value_loss, entropy, _, _ = self._losses(*(v[idx] for v in data))
                loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy
                grad_norm += _step(loss, self.ppo, self.ppo_params)
                steps += 1
        metrics.update(ppo_updates=steps, ppo_sample_uses=n * PPO_EPOCHS, ppo_grad_norm=grad_norm / steps,
                       wm_labels=0, aux_updates=0, aux_sample_uses=0,
                       wm_mse_source=None, wm_mse_pre=None, wm_mse_post=None)
        if self.aux_opt is not None and valid.any():
            metrics.update(self._fit_position(obs[valid], torch.from_numpy(arrays['action'][valid]),
                                              torch.from_numpy(labels[valid])))
        # Final policy includes the aux step, whose change to the readout
        # matters to the KL diagnostic even though it was outside PPO's loss.
        metrics.update(self._snapshot(data, 'post'))
        self.policy.increment_step(n)
        if not all(np.isfinite(v) for v in metrics.values() if v is not None):
            raise FloatingPointError('Nonfinite rollout update diagnostic')
        return metrics
