"""ML-Agents entry point for the Walker residual PPO experiment."""
import hashlib
import os
from pathlib import Path

from mlagents import plugins
from mlagents.torch_utils import default_device, torch
from mlagents.trainers.learn import main
if os.environ.get("WALKER_RECIPE_CPU") == "1":
    torch.set_default_device('cpu')
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.ppo.optimizer_torch import PPOSettings
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.torch_entities.networks import SimpleActor


FOUNDATION_SHA256 = "36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128"


def load_foundation_weights(checkpoint):
    if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != FOUNDATION_SHA256:
        raise ValueError("Expected the official flat-foundation-v1 Walker checkpoint")
    return torch.load(checkpoint, map_location="cpu", weights_only=True)["Policy"]


class ResidualActor(SimpleActor):
    def __init__(self, observation_specs, network_settings, action_spec, checkpoint, alpha):
        super().__init__(observation_specs, network_settings, action_spec)
        body = [i for i, spec in enumerate(observation_specs) if spec.shape == (243,)]
        context = [i for i, spec in enumerate(observation_specs) if spec.shape in ((3,), (8,))]
        if len(observation_specs) != 2 or len(body) != 1 or len(context) != 1:
            raise ValueError("Walker must supply independent 243D body and 3D terrain or 8D terrain/dynamics observations")
        if action_spec.continuous_size != 39 or action_spec.discrete_size:
            raise ValueError("Walker must have exactly 39 continuous actions")
        self.body_index, self.context_index = body[0], context[0]
        self.alpha = alpha
        if not 0 <= alpha <= 1:
            raise ValueError("Residual amplitude must be in [0, 1]")
        foundation = SimpleActor(
            [observation_specs[self.body_index]],
            NetworkSettings(normalize=True, hidden_units=256, num_layers=3),
            action_spec,
        )
        weights = load_foundation_weights(checkpoint)
        foundation.load_state_dict(weights, strict=True)
        foundation.requires_grad_(False).eval().to(default_device())
        # The immutable foundation is supplied separately on reload, outside PPO's optimizer.
        object.__setattr__(self, "foundation", foundation)
        distribution = self.action_model._continuous_distribution
        with torch.no_grad():
            distribution.mu.weight.zero_()
            distribution.mu.bias.zero_()
            distribution.log_sigma.fill_(-1.0)
        self.reported_context = False

    def base_action(self, inputs):
        with torch.no_grad():
            encoding, _ = self.foundation.network_body([inputs[self.body_index]])
            distribution = self.foundation.action_model._get_dists(encoding, None).continuous
            return distribution.deterministic_sample().clamp(-3, 3) / 3

    def compose(self, base, latent):
        return (base + self.alpha * latent.tanh()).clamp(-1, 1)

    def get_action_and_stats(self, inputs, masks=None, memories=None, sequence_length=1):
        latent, stats, memory = super().get_action_and_stats(
            inputs, masks, memories, sequence_length
        )
        if not self.reported_context:
            print("Walker context observations:", inputs[self.context_index].tolist(), flush=True)
            self.reported_context = True
        base = self.base_action(inputs)
        correction = self.alpha * latent.continuous_tensor.tanh()
        unclipped = base + correction
        action = self.compose(base, latent.continuous_tensor)
        self.last_action_stats = {
            "Residual/Mean Absolute Correction": correction.abs().mean().item(),
            "Residual/Clipped Fraction": (unclipped.abs() > 1).float().mean().item(),
        }
        stats["env_action"] = AgentAction(action, None).to_action_tuple()
        return latent, stats, memory

    def forward(self, inputs, masks=None, memories=None):
        encoding, _ = self.network_body(inputs, memories=memories)
        distribution = self.action_model._get_dists(encoding, masks).continuous
        base = self.base_action(inputs)
        return (
            self.version_number,
            self.memory_size_vector,
            self.compose(base, distribution.exported_model_output()),
            self.continuous_act_size_vector,
            self.compose(base, distribution.deterministic_sample()),
        )


class ResidualPolicy(TorchPolicy):
    def get_action(self, decision_requests, worker_id=0):
        result = super().get_action(decision_requests, worker_id)
        if len(decision_requests) and hasattr(self, "residual_stats"):
            for key, value in self.actor.last_action_stats.items():
                self.residual_stats.add_stat(key, value)
        return result


class ResidualPPO(PPOTrainer):
    def create_policy(self, parsed_behavior_id, behavior_spec):
        settings = self.trainer_settings.network_settings
        if self.shared_critic or settings.memory is not None:
            raise ValueError("Walker residual PPO requires a separate critic and no recurrent memory")
        policy = ResidualPolicy(
            self.seed, behavior_spec, settings, ResidualActor,
            {"checkpoint": os.environ["WALKER_FOUNDATION"],
             "alpha": float(os.environ.get("WALKER_RESIDUAL_ALPHA", "0.1"))},
        )
        policy.residual_stats = self._stats_reporter
        return policy


class FineTunePPO(PPOTrainer):
    def create_policy(self, parsed_behavior_id, behavior_spec):
        policy = super().create_policy(parsed_behavior_id, behavior_spec)
        policy.actor.load_state_dict(load_foundation_weights(os.environ["WALKER_FOUNDATION"]), strict=True)
        return policy


if __name__ == "__main__":
    plugins.all_trainer_types["walker_residual"] = ResidualPPO
    plugins.all_trainer_settings["walker_residual"] = PPOSettings
    plugins.all_trainer_types["walker_finetune"] = FineTunePPO
    plugins.all_trainer_settings["walker_finetune"] = PPOSettings
    main()
