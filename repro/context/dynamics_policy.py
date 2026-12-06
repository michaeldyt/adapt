"""Stock Walker PPO with a stateless feature transform *before* vector normalization.

The shared CLI registers the world predictor variants and analytic traction PPO.
Only `experiment.py prepare` needs an external predictor file. Training, resume,
ONNX export and evaluation use the predictor embedded in the policy checkpoint.
"""
from __future__ import annotations

import math

from mlagents import plugins
from mlagents.torch_utils import torch
from mlagents.trainers.model_saver.torch_model_saver import TorchModelSaver
from mlagents.trainers.ppo.optimizer_torch import PPOSettings
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.settings import SerializationSettings
from mlagents.trainers.torch_entities.encoders import VectorInput

from experiment import DIRECT_WORLD_METHODS, DYNAMICS_METHODS, WORLD_METHODS, require, strict_load

# Persist a schema tag: world-motion and world-random intentionally have identical
# shapes, and otherwise traction would be indistinguishable from raw by state keys.
METHOD_TAG = {"world-motion": 1, "world-random": 2, "traction": 3,
              "world-motion-raw": 4, "world-random-raw": 5,
              "world-legacy600-raw": 6, "world-joints600-raw": 7}
PROCESSOR = "network_body.observation_encoder.processors.0."
PROCESSOR_ALIAS = "network_body.processors.0."
# Opset 11 supports negative Unsqueeze axes for the batched conditional features.
DYNAMICS_ONNX_OPSET = 11


def traction_features(raw):
    """Dimensionless proxies; f is a scale of nominal static friction 0.6."""
    log_f = raw[..., 243]
    radians = raw[..., 244] * math.radians(15)
    sine, cosine = radians.sin(), radians.cos()
    tangent = sine / cosine
    mu = 0.6 * log_f.exp()
    return torch.stack((log_f, sine, cosine - 1, tangent, tangent / mu,
                        mu * cosine - sine.abs() - 0.6), dim=-1)


class DynamicsInput(VectorInput):
    def __init__(self, original, method):
        # Reuse the normalizer, including its legacy state_dict names.
        super().__init__(249, normalize=False)
        self.normalizer = original.normalizer
        self.context_method = method
        self.register_buffer("method_tag", self.normalizer.normalization_steps.new_tensor(METHOD_TAG[method]))
        self.predictor = None
        if method in WORLD_METHODS:
            # A shell for strict loading, not another random draw in the PPO run.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                if method == "world-joints600-raw":
                    from plateau_readout import JointReadout
                    model = JointReadout()
                else:
                    from walker_dynamics import MotionModel
                    model = MotionModel()
            self.predictor = model.to(self.normalizer.running_mean).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.predictor is not None:
            self.predictor.eval()
        return self

    def transform(self, raw):
        raw = raw.to(self.normalizer.running_mean.device)
        with torch.no_grad():
            features = traction_features(raw) if self.predictor is None else self.predictor.features(raw)
        if self.context_method in DIRECT_WORLD_METHODS:
            return torch.cat((raw[..., :243], features, raw[..., 243:245]), dim=-1)
        return torch.cat((raw[..., :243], features), dim=-1)

    def forward(self, inputs):
        return self.normalizer(self.transform(inputs))

    def update_normalization(self, inputs):
        self.normalizer.update(self.transform(inputs))


def install_processor(module, method):
    require(method in DYNAMICS_METHODS, f"Not a dynamics policy: {method}")
    body = module.network_body
    processors = body.observation_encoder.processors
    require(body.processors is processors and len(processors) == 1 and body.normalize
            and not body.use_lstm and body.observation_encoder.total_goal_enc_size == 0,
            "Expected the foundation's single shared, normalized Walker vector processor")
    original = processors[0]
    if isinstance(original, DynamicsInput):
        require(original.context_method == method, "Cannot replace an existing dynamics method")
        return
    layers = body._body_endoder.seq_layers
    require(type(original) is VectorInput and original.normalizer is not None
            and original.normalizer.running_mean.shape == (249,) and len(layers) == 6
            and [tuple(layers[i].weight.shape) for i in (0, 2, 4)] == [(256, 249), (256, 256), (256, 256)],
            "Expected a normalized Walker 249->256x3 MLP")
    if method in DIRECT_WORLD_METHODS:
        # Widen the existing Linear (also referenced by LinearEncoder.layers)
        # without drawing new weights or changing its bias/optimizer ordering.
        first = layers[0]
        first.weight = torch.nn.Parameter(torch.nn.functional.pad(first.weight.detach(), (0, 2)))
        first.in_features = first.weight.size(1)
        body.observation_encoder.embedding_sizes[0] = first.in_features
        body.observation_encoder._total_enc_size = first.in_features
        norm = original.normalizer
        norm.running_mean = torch.nn.functional.pad(norm.running_mean, (0, 2))
        norm.running_variance = torch.cat((norm.running_variance,
                                           norm.normalization_steps.to(norm.running_variance).expand(2)))
    processors[0] = DynamicsInput(original, method)


def predictor_state(state):
    prefix = PROCESSOR + "predictor."
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def shared_predictor_state(checkpoint):
    actor = predictor_state(checkpoint["Policy"])
    critic = predictor_state(checkpoint["Optimizer:critic"])
    require(actor.keys() == critic.keys() and all(actor[k].equal(critic[k]) for k in actor),
            "Actor/critic predictors differ")
    return actor


def check_fixed_update(actor, critic, optimizer, raw):
    """Exercise a real normalization/Adam step in memory; never save these changes."""
    members = (actor, critic)
    opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    before = []
    for module in members:
        module.train()
        proc = module.network_body.processors[0]
        predictor = proc.predictor
        before.append({} if predictor is None else
                      {key: value.clone() for key, value in predictor.state_dict().items()})
        require(predictor is None or (not predictor.training and all(
            not p.requires_grad and id(p) not in opt_ids for p in predictor.parameters())),
            "A predictor is trainable or registered with Adam")
        proc.update_normalization(raw)
    optimizer.zero_grad(set_to_none=True)
    encoding = actor.network_body([raw])[0]
    mean = actor.action_model._get_dists(encoding, None).continuous.mean
    value = critic([raw])[0]["extrinsic"]
    (mean.mean() + value.mean()).backward()
    optimizer.step()
    changes = {}
    for name, module, frozen in zip(("actor", "critic"), members, before):
        predictor = module.network_body.processors[0].predictor
        if predictor is not None:
            require(all(p.grad is None for p in predictor.parameters()) and all(
                frozen[k].equal(v) for k, v in predictor.state_dict().items()),
                "Predictor weights or statistics changed in the policy update")
        # All migrated fusion columns start at exactly zero in both networks.
        weight = module.network_body._body_endoder.seq_layers[0].weight.detach()
        change = weight[:, 243:249].abs().max().item()
        require(math.isfinite(change) and change > 0, "Feature fusion did not learn")
        changes[name + "_fusion_max_abs_change"] = change
        if module.network_body.processors[0].context_method in DIRECT_WORLD_METHODS:
            per_column = weight[:, 243:].abs().amax(dim=0)
            require(torch.isfinite(per_column).all().item() and (per_column > 0).all().item(),
                    f"{name}: expected all six forecast and both direct columns to learn")
            changes[name + "_fusion_max_abs_change_by_column"] = per_column.tolist()
    return {"optimizer_steps": 1, "checkpoint_saved": False, **changes,
            "predictors_unchanged": True if actor.network_body.processors[0].predictor is not None else None}


def make_adam(actor, critic, learning_rate):
    # Keep *exactly* the original padded PPO parameter group (including the
    # actor's non-trainable ML-Agents export constants), but never the predictor.
    parameters = [p for module in (actor, critic) for name, p in module.named_parameters()
                  if not name.startswith(PROCESSOR + "predictor.")]
    return torch.optim.Adam(parameters, lr=learning_rate)


class DynamicsModelSaver(TorchModelSaver):
    """The upstream saver warns/continues on partial loads; these studies must not."""
    def _load_model(self, load_path, policy=None, reset_global_steps=False):
        saved = torch.load(load_path, map_location="cpu", weights_only=True)
        modules = self.modules if policy is None else policy.get_modules()
        require((set(modules) == set(saved) if policy is None else set(modules) <= set(saved)),
                "Wrong dynamics checkpoint module set")
        if "Optimizer:critic" in modules:
            shared_predictor_state(saved)
        for name, module in modules.items():
            if isinstance(module, torch.nn.Module):
                strict_load(module, saved[name])
            else:
                module.load_state_dict(saved[name])
        if reset_global_steps:
            (self.policy if policy is None else policy).set_step(0)


class DynamicsPPOTrainer(PPOTrainer):
    @staticmethod
    def create_model_saver(trainer_settings, model_path, load):
        require(load or trainer_settings.init_path, "Dynamics PPO requires a prepared checkpoint or resume")
        saver = DynamicsModelSaver(trainer_settings, model_path, load)
        if load:
            # Our generated YAML retains init_path. Explicit --resume must read
            # the run's current checkpoint, not the original step-zero migration.
            saver.initialize_path = None
        return saver

    @property
    def method(self):
        return self.trainer_settings.trainer_type.removesuffix("_ppo").replace("_", "-")

    def create_policy(self, parsed_behavior_id, behavior_spec):
        require(not self.shared_critic and len(behavior_spec.observation_specs) == 1
                and behavior_spec.observation_specs[0].shape == (249,)
                and behavior_spec.action_spec.continuous_size == 39
                and behavior_spec.action_spec.discrete_size == 0,
                "Dynamics PPO requires independent Walker networks, 249 inputs and 39 continuous actuators")
        policy = super().create_policy(parsed_behavior_id, behavior_spec)
        install_processor(policy.actor, self.method)
        return policy

    def create_optimizer(self):
        optimizer = super().create_optimizer()
        install_processor(optimizer.critic, self.method)
        optimizer.optimizer = make_adam(self.policy.actor, optimizer.critic,
                                        self.trainer_settings.hyperparameters.learning_rate)
        return optimizer


def main():
    # Process-local deployment setting only; evaluation and PPO both use PyTorch.
    SerializationSettings.onnx_opset = DYNAMICS_ONNX_OPSET
    for method in DYNAMICS_METHODS:
        name = method.replace("-", "_") + "_ppo"
        plugins.all_trainer_types[name] = DynamicsPPOTrainer
        plugins.all_trainer_settings[name] = PPOSettings
    from mlagents.trainers import learn
    learn.main()


if __name__ == "__main__":
    main()
