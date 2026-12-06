"""FiLM Walker context conditioning with the repository's unchanged PPO update.

Run .venv-walker/bin/python repro/context/film.py <yaml> ... with
trainer_type: film_ppo and context_mode=1. The normalized input is 243 state
values followed by [log(mu), slope/15, 0, 0, 0, 0]. Independent actor/critic
conditioners modulate the first state linear output before its existing Swish
activation; all three foundation activations remain unchanged.
"""
from __future__ import annotations

from mlagents import plugins
from mlagents.torch_utils import torch
from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.ppo.optimizer_torch import PPOSettings, TorchPPOOptimizer
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.torch_entities.encoders import VectorInput
from mlagents.trainers.torch_entities.layers import LinearEncoder
from mlagents_envs.base_env import BehaviorSpec


TRAINER_NAME = "film_ppo"
PROPRIOCEPTIVE_SIZE = 243
OBSERVATION_SIZE = 249
HIDDEN_SIZE = 256
CONDITIONER_PARAMETERS = (2 * 16 + 16) + (16 * 512 + 512)
REMOVED_INPUT_PARAMETERS = HIDDEN_SIZE * (OBSERVATION_SIZE - PROPRIOCEPTIVE_SIZE)
ADDITIONAL_ACTOR_CRITIC_PARAMETERS = 2 * (CONDITIONER_PARAMETERS - REMOVED_INPUT_PARAMETERS)


class FiLMContextLinear(torch.nn.Linear):
    """A contiguous state-only linear followed by bounded identity-initial FiLM."""

    def __init__(self, linear: torch.nn.Linear):
        torch.nn.Module.__init__(self)
        self.in_features = PROPRIOCEPTIVE_SIZE
        self.out_features = HIDDEN_SIZE
        # Clone only the used columns: no raw-context bypass or dead parameters.
        self.weight = torch.nn.Parameter(
            linear.weight[:, :PROPRIOCEPTIVE_SIZE].detach().clone(
                memory_format=torch.contiguous_format
            ),
            requires_grad=linear.weight.requires_grad,
        )
        self.bias = linear.bias
        self.conditioner = torch.nn.Sequential(
            torch.nn.Linear(2, 16, device=self.weight.device, dtype=self.weight.dtype),
            torch.nn.ELU(),
            torch.nn.Linear(16, 2 * HIDDEN_SIZE, device=self.weight.device, dtype=self.weight.dtype),
        )
        torch.nn.init.zeros_(self.conditioner[2].weight)
        torch.nn.init.zeros_(self.conditioner[2].bias)
        self.train(linear.training)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        state = super().forward(inputs[..., :PROPRIOCEPTIVE_SIZE])
        modulation = self.conditioner(inputs[..., PROPRIOCEPTIVE_SIZE:PROPRIOCEPTIVE_SIZE + 2])
        delta_gamma, beta = modulation.split(HIDDEN_SIZE, dim=-1)
        return (1.0 + 0.5 * torch.tanh(delta_gamma)) * state + 0.5 * torch.tanh(beta)


def has_film(module: torch.nn.Module) -> bool:
    """Whether an actor or critic has the FiLM first-layer replacement."""
    body = getattr(module, "network_body", None)
    encoder = getattr(body, "_body_endoder", None)
    layers = getattr(encoder, "seq_layers", None)
    return layers is not None and len(layers) > 0 and isinstance(layers[0], FiLMContextLinear)


def install_film(module: torch.nn.Module) -> None:
    """Install before checkpoint loading and the final training Adam is created.

    Repeated calls leave trained weights untouched. Normalization stays upstream
    over all 249 values, while the state linear uses exactly the first 243.
    """
    if has_film(module):
        return
    body = getattr(module, "network_body", None)
    if body is None or not body.normalize or body.use_lstm:
        raise ValueError("FiLM requires a normalized, nonrecurrent network body")
    observation_encoder = body.observation_encoder
    processors = observation_encoder.processors
    if (
        len(processors) != 1
        or not isinstance(processors[0], VectorInput)
        or processors[0].normalizer is None
        or tuple(processors[0].normalizer.running_mean.shape) != (OBSERVATION_SIZE,)
        or observation_encoder.total_enc_size != OBSERVATION_SIZE
        or observation_encoder.total_goal_enc_size != 0
    ):
        raise ValueError("FiLM requires one normalized 249-value vector observation")
    body_encoder = body._body_endoder
    if not isinstance(body_encoder, LinearEncoder) or len(body_encoder.seq_layers) != 6:
        raise ValueError("FiLM requires the foundation's three-layer LinearEncoder")
    first = body_encoder.seq_layers[0]
    if (
        type(first) is not torch.nn.Linear
        or first.in_features != OBSERVATION_SIZE
        or first.out_features != HIDDEN_SIZE
        or tuple(first.weight.shape) != (HIDDEN_SIZE, OBSERVATION_SIZE)
        or first.bias is None
        or any(type(body_encoder.seq_layers[index]) is not torch.nn.Linear
               or body_encoder.seq_layers[index].in_features != HIDDEN_SIZE
               or body_encoder.seq_layers[index].out_features != HIDDEN_SIZE
               for index in (2, 4))
    ):
        raise ValueError("FiLM requires a biased 256x249 first layer and two 256x256 layers")
    original_parameters = sum(parameter.numel() for parameter in module.parameters())
    replacement = FiLMContextLinear(first)
    body_encoder.seq_layers[0] = replacement
    body_encoder.layers[0] = replacement
    conditioner_parameters = sum(parameter.numel() for parameter in replacement.conditioner.parameters())
    added_parameters = sum(parameter.numel() for parameter in module.parameters()) - original_parameters
    if (conditioner_parameters != CONDITIONER_PARAMETERS or conditioner_parameters != 8752
            or added_parameters != CONDITIONER_PARAMETERS - REMOVED_INPUT_PARAMETERS
            or 2 * added_parameters != ADDITIONAL_ACTOR_CRITIC_PARAMETERS
            or ADDITIONAL_ACTOR_CRITIC_PARAMETERS != 14432
            or not replacement.weight.is_contiguous()):
        raise ValueError("Unexpected FiLM parameter count or noncontiguous state weights")


class FiLMPPOTrainer(PPOTrainer):
    """Standard PPO with separate identity-initial actor and critic FiLM."""

    @staticmethod
    def get_trainer_name() -> str:
        return TRAINER_NAME

    def create_policy(
        self, parsed_behavior_id: BehaviorIdentifiers, behavior_spec: BehaviorSpec
    ) -> TorchPolicy:
        if self.shared_critic:
            raise ValueError("film_ppo requires shared_critic: false")
        if (
            len(behavior_spec.observation_specs) != 1
            or behavior_spec.observation_specs[0].shape != (OBSERVATION_SIZE,)
            or behavior_spec.action_spec.continuous_size != 39
            or behavior_spec.action_spec.discrete_size != 0
        ):
            raise ValueError("film_ppo requires Walker's 249 observations and 39 continuous actions")
        policy = super().create_policy(parsed_behavior_id, behavior_spec)
        install_film(policy.actor)
        return policy

    def create_optimizer(self) -> TorchPPOOptimizer:
        if self.shared_critic:
            raise ValueError("film_ppo requires shared_critic: false")
        if not has_film(self.policy.actor):
            raise ValueError("film_ppo requires the FiLM actor before creating its optimizer")
        optimizer = super().create_optimizer()
        install_film(optimizer.critic)
        # Match learned.py's trainer lifecycle: replace the unused construction
        # Adam before add_policy loads any state, including the prepared Adam.
        # Both independent conditioners are present in this final optimizer.
        optimizer.optimizer = torch.optim.Adam(
            list(self.policy.actor.parameters()) + list(optimizer.critic.parameters()),
            lr=self.trainer_settings.hyperparameters.learning_rate,
        )
        return optimizer


def main() -> None:
    """Register the trainer before the standard ML-Agents CLI parses YAML."""
    plugins.all_trainer_types[TRAINER_NAME] = FiLMPPOTrainer
    plugins.all_trainer_settings[TRAINER_NAME] = PPOSettings
    from mlagents.trainers import learn

    learn.main()


if __name__ == "__main__":
    main()
