"""Learned Walker context encoder using the repository's unchanged PPO update.

Run with .venv-walker/bin/python repro/context/learned.py <yaml> ... and
trainer_type: learned_ppo. Unity must supply context_mode=1 observations:
243 proprioceptive values followed by [log(mu), slope/15, 0, 0, 0, 0].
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


TRAINER_NAME = "learned_ppo"
PROPRIOCEPTIVE_SIZE = 243
OBSERVATION_SIZE = 249
HIDDEN_SIZE = 256


class LearnedContextLinear(torch.nn.Linear):
    """Keep fusion weight/bias keys while encoding two normalized raw features.

    The encoder adds (2*16+16) + (16*6+6) = 150 trainable parameters.
    Normalization remains upstream, over the original 249 raw observations.
    """

    def __init__(self, linear: torch.nn.Linear):
        # Adopt existing Parameters instead of allocating/reinitializing the
        # 256x249 foundation layer. Their names and registration order stay intact.
        torch.nn.Module.__init__(self)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(2, 16, device=self.weight.device, dtype=self.weight.dtype),
            torch.nn.ELU(),
            torch.nn.Linear(16, 6, device=self.weight.device, dtype=self.weight.dtype),
        )
        # Only fusion columns start at zero. Random encoder weights are essential:
        # after the fusion columns learn, gradients can reach both encoder layers.
        with torch.no_grad():
            self.weight[:, PROPRIOCEPTIVE_SIZE:].zero_()
        self.train(linear.training)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        context = self.encoder(inputs[..., PROPRIOCEPTIVE_SIZE:PROPRIOCEPTIVE_SIZE + 2])
        fused = torch.cat((inputs[..., :PROPRIOCEPTIVE_SIZE], context), dim=-1)
        return super().forward(fused)


def has_encoder(module: torch.nn.Module) -> bool:
    """Whether an actor or critic has this learned first-layer replacement."""
    body = getattr(module, "network_body", None)
    encoder = getattr(body, "_body_endoder", None)
    layers = getattr(encoder, "seq_layers", None)
    return layers is not None and len(layers) > 0 and isinstance(layers[0], LearnedContextLinear)


def install_encoder(module: torch.nn.Module) -> None:
    """Install once on the normalized, nonrecurrent 249-input Walker network.

    Install before optimizer construction and checkpoint loading. Repeated calls
    leave trained weights untouched. All normalizer buffers and foundation
    parameters are retained, except the six fusion columns zeroed on first install.
    """
    if has_encoder(module):
        return
    body = getattr(module, "network_body", None)
    if body is None or not body.normalize or body.use_lstm:
        raise ValueError("Learned context requires a normalized, nonrecurrent network body")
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
        raise ValueError("Learned context requires one normalized 249-value vector observation")
    body_encoder = body._body_endoder
    if not isinstance(body_encoder, LinearEncoder) or len(body_encoder.seq_layers) != 6:
        raise ValueError("Learned context requires the foundation's three-layer LinearEncoder")
    first = body_encoder.seq_layers[0]
    if (
        type(first) is not torch.nn.Linear
        or first.in_features != OBSERVATION_SIZE
        or first.out_features != HIDDEN_SIZE
        or tuple(first.weight.shape) != (HIDDEN_SIZE, OBSERVATION_SIZE)
        or first.bias is None
    ):
        raise ValueError("Learned context requires a biased 256x249 first linear layer")
    replacement = LearnedContextLinear(first)
    body_encoder.seq_layers[0] = replacement
    # LinearEncoder also retains its construction-time Python list of layers.
    body_encoder.layers[0] = replacement


class LearnedPPOTrainer(PPOTrainer):
    """Standard PPO with independent learned context encoders in actor/critic."""

    @staticmethod
    def get_trainer_name() -> str:
        return TRAINER_NAME

    def create_policy(
        self, parsed_behavior_id: BehaviorIdentifiers, behavior_spec: BehaviorSpec
    ) -> TorchPolicy:
        if self.shared_critic:
            raise ValueError("learned_ppo requires shared_critic: false")
        if (
            len(behavior_spec.observation_specs) != 1
            or behavior_spec.observation_specs[0].shape != (OBSERVATION_SIZE,)
            or behavior_spec.action_spec.continuous_size != 39
            or behavior_spec.action_spec.discrete_size != 0
        ):
            raise ValueError("learned_ppo requires Walker's 249 observations and 39 continuous actions")
        policy = super().create_policy(parsed_behavior_id, behavior_spec)
        install_encoder(policy.actor)
        # SimpleActor.forward is unchanged: ONNX traverses the same encoder used
        # by get_action_and_stats/get_stats, not a separate inference wrapper.
        return policy

    def create_optimizer(self) -> TorchPPOOptimizer:
        if self.shared_critic:
            raise ValueError("learned_ppo requires shared_critic: false")
        if not has_encoder(self.policy.actor):
            raise ValueError("learned_ppo requires the learned actor before creating its optimizer")
        optimizer = super().create_optimizer()
        install_encoder(optimizer.critic)
        # OnPolicyTrainer.add_policy registers modules and loads the checkpoint
        # only after this returns. Include both encoders in precisely the same
        # single-group order used by experiment.py's prepared checkpoint.
        optimizer.optimizer = torch.optim.Adam(
            list(self.policy.actor.parameters()) + list(optimizer.critic.parameters()),
            lr=self.trainer_settings.hyperparameters.learning_rate,
        )
        return optimizer


def main() -> None:
    """Register through the supported trainer dictionaries before CLI parsing."""
    plugins.all_trainer_types[TRAINER_NAME] = LearnedPPOTrainer
    plugins.all_trainer_settings[TRAINER_NAME] = PPOSettings
    from mlagents.trainers import learn

    learn.main()


if __name__ == "__main__":
    main()
