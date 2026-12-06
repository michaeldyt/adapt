"""Stage-2 Walker: full PPO fine-tuning with seven true episode parameters.

The Unity observation is always 250-wide. Only its 243 state coordinates go
through the foundation's running normalizer: neither centering by the training
pool nor the stock +/-5 clamp can erase an out-of-distribution body parameter.
The actor and critic have independent fusion weights. Both retain the exact
foundation affine on state; zero initial context projections leave it unchanged.
"""
from __future__ import annotations

from pathlib import Path

from mlagents import plugins
from mlagents.torch_utils import torch
from mlagents.trainers.ppo.optimizer_torch import PPOSettings
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.settings import SerializationSettings
from mlagents.trainers.torch_entities.encoders import VectorInput

from dynamics_policy import (DYNAMICS_ONNX_OPSET, DynamicsModelSaver, make_adam,
                             shared_predictor_state)
from experiment import make_policy, make_critic, require, strict_load, torch_setup

STATE = 243
WIDTH = 250
WORLD = "world-joints-raw"
CONTRAST = "world-contrast-raw"
LATENT_RANDOM = "world-latent-random-raw"
LATENT_POS = "world-latent-pos-raw"
LATENT_POSVEL = "world-latent-posvel-raw"
LATENT_POSVEL32 = "world-latent-posvel32-raw"
LATENT_POSVEL64 = "world-latent-posvel64-raw"
TOKEN_CONCAT = "world-token-concat-raw"
TOKEN_ATTN = "world-token-attn-raw"
TOKEN_METHODS = frozenset((TOKEN_CONCAT, TOKEN_ATTN))
# Stable serialized tags, disjoint from the older terrain-policy tags. Values
# and widths are explicit: reordering the registry cannot reinterpret weights.
SCHEMA = {"none": (101, 0), "terrain-only": (102, 2), "raw": (103, 7),
          "interaction": (104, 14), "learned": (105, 7), "film": (106, 7),
          WORLD: (107, 13), CONTRAST: (108, 13), LATENT_RANDOM: (109, 23),
          LATENT_POS: (110, 23), LATENT_POSVEL: (111, 23),
          TOKEN_CONCAT: (112, 23), TOKEN_ATTN: (113, 23),
          LATENT_POSVEL32: (114, 39), LATENT_POSVEL64: (115, 71)}
POSVEL_WIDTHS = {m: SCHEMA[m][1] - 7 for m in (LATENT_POSVEL, LATENT_POSVEL32, LATENT_POSVEL64)}
LATENT_METHODS = frozenset((LATENT_RANDOM, LATENT_POS, *POSVEL_WIDTHS))
WORLD_METHODS = LATENT_METHODS | TOKEN_METHODS | {WORLD, CONTRAST}


def interaction_features(c):
    """Seven main effects, then f*s, d*(LA,RA,LL,RL), s*(LL,RL).

    Terrain slope and available friction jointly influence traction; damping
    acts on limbs of differing inertia; grade changes the loading of each leg.
    Each product is a distinct monomial in the centered, dimensionless inputs.
    No sum/difference duplicates or absolute values discard left/right signs.
    """
    slope = c[..., 1:2]
    return torch.cat((c, c[..., :1] * slope, c[..., 2:3] * c[..., 3:7],
                      slope * c[..., 5:7]), dim=-1)


class BodyInput(VectorInput):
    def __init__(self, method, original):
        super().__init__(STATE, normalize=True)
        self.to(original.normalizer.running_mean)
        self.method = method
        self.register_buffer("method_tag", self.normalizer.normalization_steps.new_tensor(SCHEMA[method][0]))
        self.predictor = None
        if method in WORLD_METHODS:
            # Checkpoint shell; constructing it must not consume the PPO RNG.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                if method in TOKEN_METHODS:
                    from body_tokens import GroupedBodyEncoder
                    model = GroupedBodyEncoder()
                elif method in LATENT_METHODS:
                    from body_latent import BodyLatentEncoder
                    model = BodyLatentEncoder(SCHEMA[method][1] - 7)
                else:
                    from body_world import BodyContrastWorld, BodyWorld
                    model = BodyContrastWorld() if method == CONTRAST else BodyWorld()
            self.predictor = model.to(self.normalizer.running_mean).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.predictor is not None:
            self.predictor.eval()
        return self

    def update_normalization(self, raw):
        self.normalizer.update(raw[..., :STATE].to(self.normalizer.running_mean.device))

    def forward(self, raw):
        raw = raw.to(self.normalizer.running_mean.device)
        state = self.normalizer(raw[..., :STATE])
        if self.method == "none":
            return state
        context = raw[..., STATE:]
        if self.method == "terrain-only":
            context = context[..., :2]
        elif self.method == "interaction":
            context = interaction_features(context)
        elif self.predictor is not None:
            with torch.no_grad():
                forecast = self.predictor.features(raw)
            context = torch.cat((forecast, context), dim=-1)
        return torch.cat((state, context), dim=-1)


class TokenAttention(torch.nn.Module):
    """Four state-conditioned 4-D query slots over four calibrated region tokens."""
    def __init__(self, **opts):
        super().__init__()
        self.query = torch.nn.Linear(WIDTH, 16, **opts)
        self.key = torch.nn.Linear(4, 4, bias=False, **opts)
        self.region = torch.nn.Parameter(torch.eye(4, **opts))

    @staticmethod
    def _tokens(x):
        return x[..., STATE:STATE + 16].reshape(*x.shape[:-1], 4, 4)

    def attention_weights(self, x):
        """From BodyInput output to [..., query_slot, region] probabilities."""
        state_env = torch.cat((x[..., :STATE], x[..., STATE + 16:]), dim=-1)
        queries = self.query(state_env).reshape(*x.shape[:-1], 4, 4)
        keys = self.key(self._tokens(x)) + self.region
        return ((queries @ keys.transpose(-2, -1)) * .5).softmax(dim=-1)

    def forward(self, x):
        # The calibrated token is its own value. A learned linear value map
        # would be redundant with the following independent fusion columns.
        readout = (self.attention_weights(x) @ self._tokens(x)).flatten(-2)
        return torch.cat((readout, x[..., STATE + 16:]), dim=-1)


class BodyAffine(torch.nn.Module):
    """First affine before the original Swish; no dead or redundant bias."""
    def __init__(self, original, method):
        super().__init__()
        self.weight = torch.nn.Parameter(original.weight[:, :STATE].detach().contiguous())
        self.bias = original.bias
        self.method = method
        width = SCHEMA[method][1]
        opts = {"device": self.weight.device, "dtype": self.weight.dtype}
        self.encoder = None
        self.attention = None
        if method == TOKEN_ATTN:
            # Restoring this checkpoint shell must not advance PPO's RNG.
            devices = [self.weight.device] if self.weight.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                self.attention = TokenAttention(**opts)
        if method in ("learned", "film"):
            self.encoder = torch.nn.Sequential(torch.nn.Linear(width, 16, **opts), torch.nn.ELU(),
                torch.nn.Linear(16, 512 if method == "film" else 6, **opts))
            width = 6
        self.fusion = None
        if method == "film":
            torch.nn.init.zeros_(self.encoder[-1].weight)
            torch.nn.init.zeros_(self.encoder[-1].bias)
        elif width:
            # Exactly equivalent to appending trainable zero columns to the
            # first affine. Keeping the state multiplication separate preserves
            # the foundation's GEMM shape at initialization for every method.
            self.fusion = torch.nn.Parameter(self.weight.new_zeros((256, width)))

    def forward(self, x):
        y = torch.nn.functional.linear(x[..., :STATE], self.weight, self.bias)
        if self.method == "none":
            return y
        c = self.attention(x) if self.attention is not None else x[..., STATE:]
        if self.encoder is not None:
            c = self.encoder(c)
        if self.method == "film":
            gamma, beta = c.split(256, dim=-1)
            return (1 + .5 * gamma.tanh()) * y + .5 * beta.tanh()
        return y + torch.nn.functional.linear(c, self.fusion)


def install_body(module, method):
    require(method in SCHEMA, f"Unknown body method: {method}")
    body = module.network_body
    obs = body.observation_encoder
    p = obs.processors
    require(body.normalize and not body.use_lstm and not obs.total_goal_enc_size
            and len(p) == 1 and p is body.processors, "Expected a single normalized Walker vector")
    if isinstance(p[0], BodyInput):
        require(p[0].method == method, "Cannot change a body policy's method")
        return
    enc = body._body_endoder
    seq = enc.seq_layers
    require(type(p[0]) is VectorInput and p[0].normalizer.running_mean.shape == (WIDTH,)
            and len(seq) == 6 and [tuple(seq[i].weight.shape) for i in (0, 2, 4)] ==
            [(256, WIDTH), (256, 256), (256, 256)], "Expected Walker 250->256x3 MLP")
    p[0] = BodyInput(method, p[0])
    obs._total_enc_size = obs.embedding_sizes[0] = STATE + SCHEMA[method][1]
    seq[0] = enc.layers[0] = BodyAffine(seq[0], method)


def make_body_policy(method, seed=0, spec=None):
    """Construct the ML-Agents TorchPolicy shell; load with experiment.strict_load."""
    policy = make_policy(WIDTH, seed=seed, spec=spec)
    install_body(policy.actor, method)
    return policy


def make_body_critic(policy):
    critic = make_critic(policy)
    install_body(critic, policy.actor.network_body.processors[0].method)
    return critic


def prepare_body(method, foundation: Path, output: Path, predictor: Path | None = None):
    """Write a fresh checkpoint file (never overwrite); no external model needed afterward."""
    require(method in SCHEMA and (predictor is not None) == (method in WORLD_METHODS),
            f"Select a body method and supply predictor weights exactly for {sorted(WORLD_METHODS)}")
    torch_setup("cpu", 0)
    old = torch.load(foundation, map_location="cpu", weights_only=True)
    require(set(old) == {"Policy", "Optimizer:critic", "Optimizer:value_optimizer", "global_step"},
            "Unsupported foundation checkpoint modules")
    source = make_policy(STATE)
    source_critic = make_critic(source)
    strict_load(source.global_step, old["global_step"])
    policy = make_body_policy(method)
    critic = make_body_critic(policy)
    world = torch.load(predictor, map_location="cpu", weights_only=True) if predictor is not None else None
    for name, before, after in (("Policy", source.actor, policy.actor),
                                ("Optimizer:critic", source_critic, critic)):
        strict_load(before, old[name])  # Reject partial or foreign foundations.
        proc = after.network_body.processors[0]
        if proc.predictor is not None:
            strict_load(proc.predictor, world)
        # All original state keys, shapes, and dtypes are retained, including
        # the complete 243-wide normalizer and both of its registered aliases.
        state = after.state_dict()
        state.update(old[name])
        strict_load(after, state)
        require(proc.normalizer.normalization_steps.item() > 0, "Invalid foundation normalization count")
    policy.set_step(0)
    optimizer = make_adam(policy.actor, critic, .0003)
    saved = {"Policy": policy.actor.state_dict(), "Optimizer:critic": critic.state_dict(),
             "global_step": policy.global_step.state_dict(), "Optimizer:value_optimizer": optimizer.state_dict()}
    if world is not None:
        shared_predictor_state(saved)
        opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        for module in (policy.actor, critic):
            model = module.network_body.processors[0].predictor
            require(not model.training and all(not p.requires_grad and id(p) not in opt_ids
                                               for p in model.parameters()), "Predictor must be frozen outside Adam")
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as stream:
        torch.save(saved, stream)
    return output


class CPUSnapshotSaver(DynamicsModelSaver):
    def export(self, output_filepath, behavior_name):
        if next(self.policy.actor.parameters()).device.type == "cpu":
            return super().export(output_filepath, behavior_name)
        from copy import copy, deepcopy
        from mlagents.trainers.torch_entities.model_serialization import ModelSerializer
        # Keep the live PPO parameters, optimizer references and device untouched.
        # All width arms follow the same export path as the grouped models.
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            snapshot = copy(self.policy)
            snapshot.actor = deepcopy(self.policy.actor).cpu().eval()
            ModelSerializer(snapshot).export_policy_model(output_filepath)


class BodyPPOTrainer(PPOTrainer):
    @staticmethod
    def create_model_saver(trainer_settings, model_path, load):
        require(load or trainer_settings.init_path, "Body PPO requires a prepared checkpoint or resume")
        method = trainer_settings.trainer_type.removeprefix("body_").removesuffix("_ppo").replace("_", "-")
        cls = CPUSnapshotSaver if method in POSVEL_WIDTHS or method in TOKEN_METHODS else DynamicsModelSaver
        saver = cls(trainer_settings, model_path, load)
        if load:
            saver.initialize_path = None
        return saver

    @property
    def method(self):
        return self.trainer_settings.trainer_type.removeprefix("body_").removesuffix("_ppo").replace("_", "-")

    def create_policy(self, parsed_behavior_id, behavior_spec):
        require(not self.shared_critic and len(behavior_spec.observation_specs) == 1
                and behavior_spec.observation_specs[0].shape == (WIDTH,)
                and behavior_spec.action_spec.continuous_size == 39 and behavior_spec.action_spec.discrete_size == 0,
                "Expected independent Walker networks with 250 inputs and 39 continuous actions")
        policy = super().create_policy(parsed_behavior_id, behavior_spec)
        install_body(policy.actor, self.method)
        return policy

    def create_optimizer(self):
        opt = super().create_optimizer()
        install_body(opt.critic, self.method)
        opt.optimizer = make_adam(self.policy.actor, opt.critic, self.trainer_settings.hyperparameters.learning_rate)
        return opt


def main():
    SerializationSettings.onnx_opset = DYNAMICS_ONNX_OPSET
    for method in SCHEMA:
        key = "body_" + method.replace("-", "_") + "_ppo"
        plugins.all_trainer_types[key] = BodyPPOTrainer
        plugins.all_trainer_settings[key] = PPOSettings
    from mlagents.trainers import learn
    learn.main()


if __name__ == "__main__":
    main()
