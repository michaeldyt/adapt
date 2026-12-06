"""Context experiment orchestration using the repository's PPO and TorchPolicy.

Run with .venv-walker/bin/python; subcommands never overwrite output directories.
Only trusted local checkpoints may be loaded (torch checkpoints use pickle).
See each subcommand's --help. No command here trains a replacement RL algorithm.
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DIRECT_WORLD_METHODS = ("world-motion-raw", "world-random-raw",
                        "world-legacy600-raw", "world-joints600-raw")
WORLD_METHODS = ("world-motion", "world-random", *DIRECT_WORLD_METHODS)
DYNAMICS_METHODS = (*WORLD_METHODS, "traction")
METHODS = {"none": 0, "raw": 1, "interaction": 2, "learned": 1, "film": 1,
           **dict.fromkeys(DYNAMICS_METHODS, 1)}
DEFAULT_METHODS = ("none", "raw", "interaction")
CONTEXT_INTERVENTIONS = (
    "correct", "neutral", "friction_mismatch", "slope_mismatch", "joint_mismatch",
)
OBSERVATION_SAMPLE_STRIDE = 5
FIRST_WEIGHT = "network_body._body_endoder.seq_layers.0.weight"
NORMALIZERS = (
    "network_body.observation_encoder.processors.0.normalizer.",
    "network_body.processors.0.normalizer.",
)
OUTCOMES = ("success", "fall", "timeout")
EPISODE_PROTOCOL = "deferred_contacts_v1"
EPISODE_SELECTION = "all_complete"
RUNTIME_FINGERPRINT_SCHEME = "unity_runtime_manifest_v2"
ROUTE = {"fixed_route": 1.0, "route_distance": 6.0, "route_speed": 2.0,
         "route_timeout": 10.0, "route_radius": 0.75, "terrain_enabled": 1.0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is not None,
            f"Unsafe identifier: {value!r}")
    return value


def fresh_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_fingerprint(path):
    """Hash deployed runtime bytes, not just Unity's generic executable launcher."""
    executable = Path(path).resolve()
    require(executable.is_file(), f"Missing Unity executable: {executable}")
    data = executable.with_name(executable.stem + "_Data")
    require(data.is_dir(), f"Missing Unity runtime data directory: {data}")
    files = [executable]
    player = executable.with_name("UnityPlayer.so")
    if player.is_file():
        files.append(player)
    data_files = []
    for directory, directories, names in os.walk(data):
        directories[:] = sorted(name for name in directories
                                if name.lower() not in {"logs", "debugcache"}
                                and Path(directory) / name != data / "ML-Agents" / "Timers")
        for name in sorted(names):
            candidate = Path(directory) / name
            if candidate.suffix.lower() not in {".log", ".pdb", ".mdb", ".dbg"}:
                data_files.append(candidate)
    require(bool(data_files), f"Empty Unity runtime data directory: {data}")
    files.extend(data_files)
    manifest = []
    digest = hashlib.sha256()
    executable_hash = None
    for candidate in sorted(files, key=lambda item: item.relative_to(executable.parent).as_posix()):
        file_hash = sha256(candidate)
        entry = {"path": candidate.relative_to(executable.parent).as_posix(),
                 "bytes": candidate.stat().st_size, "sha256": file_hash}
        manifest.append(entry)
        digest.update((json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
        if candidate == executable:
            executable_hash = file_hash
    return {"env_executable_sha256": executable_hash,
            "env_runtime_sha256": digest.hexdigest(),
            "env_runtime_fingerprint_scheme": RUNTIME_FINGERPRINT_SCHEME,
            "env_runtime_manifest": manifest}


def effective_runtime_fingerprint(run):
    """Keep historical-only analysis possible without equating launcher and runtime hashes."""
    if "env_runtime_sha256" not in run:
        require("env_runtime_fingerprint_scheme" not in run,
                "Runtime fingerprint scheme present without a runtime digest")
        return ("legacy_executable_only", run["env_sha256"])
    require(run.get("env_runtime_fingerprint_scheme") in {"unity_runtime_manifest_v1", RUNTIME_FINGERPRINT_SCHEME},
            "Unknown or missing runtime fingerprint scheme")
    digest = run["env_runtime_sha256"]
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
            "Invalid runtime fingerprint")
    return (run["env_runtime_fingerprint_scheme"], digest)


def save_json(path, data):
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_csv(path, rows):
    require(bool(rows), "Cannot write an empty table")
    with open(path, "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def torch_setup(device, seed):
    # Must be set before CUDA initialization; CPU/GPU are individually reproducible,
    # not claimed bit-identical to each other or across Unity/driver versions.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    from mlagents.torch_utils import torch, set_torch_config
    from mlagents.trainers.settings import TorchSettings
    set_torch_config(TorchSettings(device=device))
    torch.set_default_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return torch


def make_policy(width, seed=0, deterministic=False, spec=None, method="none"):
    from mlagents_envs.base_env import (
        ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType,
    )
    from mlagents.trainers.settings import NetworkSettings
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents.trainers.torch_entities.networks import SimpleActor
    require(method in METHODS, f"Unknown context method: {method}")
    if spec is None:
        spec = BehaviorSpec(
            [ObservationSpec((width,), (DimensionProperty.NONE,),
                             ObservationType.DEFAULT, "VectorSensor")],
            ActionSpec.create_continuous(39),
        )
    require(len(spec.observation_specs) == 1 and spec.observation_specs[0].shape == (width,),
            f"Expected one {width}-dimensional observation, got {spec.observation_specs}")
    require(spec.action_spec.continuous_size == 39 and spec.action_spec.discrete_size == 0,
            f"Unexpected action specification: {spec.action_spec}")
    policy = TorchPolicy(seed, spec, NetworkSettings(normalize=True, hidden_units=256,
                         num_layers=3, deterministic=deterministic), SimpleActor,
                         {"conditional_sigma": False, "tanh_squash": False})
    if method == "learned":
        from learned import install_encoder
        install_encoder(policy.actor)
    elif method == "film":
        from film import install_film
        install_film(policy.actor)
    elif method in DYNAMICS_METHODS:
        from dynamics_policy import install_processor
        install_processor(policy.actor, method)
    return policy


def make_critic(policy):
    from mlagents.trainers.torch_entities.networks import ValueNetwork
    critic = ValueNetwork(["extrinsic"], policy.behavior_spec.observation_specs,
                          policy.network_settings)
    from learned import has_encoder, install_encoder
    if has_encoder(policy.actor):
        install_encoder(critic)
    from film import has_film, install_film
    if has_film(policy.actor):
        install_film(critic)
    method = getattr(policy.actor.network_body.processors[0], "context_method", None)
    if method in DYNAMICS_METHODS:
        from dynamics_policy import install_processor
        install_processor(critic, method)
    return critic


def load_checkpoint(path, torch):
    return torch.load(Path(path).resolve(), map_location="cpu", weights_only=False)


def strict_load(module, state):
    expected = module.state_dict()
    require(set(expected) == set(state),
            f"State keys differ: missing={set(expected)-set(state)}, extra={set(state)-set(expected)}")
    for key, value in state.items():
        require(expected[key].shape == value.shape and expected[key].dtype == value.dtype,
                f"State shape/dtype mismatch at {key}: {value.shape}/{value.dtype}")
    if "network_body.processors.0.method_tag" in expected:
        from dynamics_policy import PROCESSOR, PROCESSOR_ALIAS
        require(state[PROCESSOR + "method_tag"].item() == expected[PROCESSOR + "method_tag"].item(),
                "Checkpoint dynamics method differs from requested method")
        for key, value in state.items():
            if key.startswith(PROCESSOR):
                require(value.equal(state[PROCESSOR_ALIAS + key[len(PROCESSOR):]]),
                        f"Aliased dynamics processor entries differ at {key}")
    module.load_state_dict(state, strict=True)


def migrate_module(state, torch, method="none"):
    result = {key: value.clone() for key, value in state.items()}
    require(state[FIRST_WEIGHT].shape == (256, 243), "Expected a 256 x 243 first layer")
    extra = 8 if method in DIRECT_WORLD_METHODS else 6
    if method != "film":
        weight = state[FIRST_WEIGHT]
        result[FIRST_WEIGHT] = torch.cat((weight, weight.new_zeros((256, extra))), dim=1)
    for prefix in NORMALIZERS:
        count = state[prefix + "normalization_steps"]
        require(count.numel() == 1 and count.item() > 0, "Invalid normalization count")
        require(state[prefix + "running_mean"].shape == (243,), "Invalid running mean")
        require(state[prefix + "running_variance"].shape == (243,), "Invalid running M2")
        mean = state[prefix + "running_mean"]
        result[prefix + "running_mean"] = torch.cat((mean, mean.new_zeros((extra,))))
        # The running variance is M2; M2=count gives new slots unit variance.
        m2 = state[prefix + "running_variance"]
        result[prefix + "running_variance"] = torch.cat((m2, count.to(m2).expand(extra)))
    for suffix in ("running_mean", "running_variance", "normalization_steps"):
        require(torch.equal(result[NORMALIZERS[0] + suffix], result[NORMALIZERS[1] + suffix]),
                "Aliased normalizer entries disagree")
    return result


def prepared_module_state(source, module, torch, method):
    state = migrate_module(source, torch, method)
    if method == "learned":
        initial = module.state_dict()
        extra = set(initial) - set(state)
        parameters = dict(module.named_parameters())
        require(len(extra) == 4 and extra <= parameters.keys() and
                all(key.startswith(FIRST_WEIGHT.rsplit(".", 1)[0] + ".")
                    for key in extra),
                "Expected exactly four learned encoder parameters")
        require(sorted(tuple(initial[key].shape) for key in extra) ==
                sorted(((16, 2), (16,), (6, 16), (6,))),
                "Expected a 2->16->6 encoder")
        require(all(torch.isfinite(initial[key]).all().item() for key in extra),
                "Encoder parameters must be finite")
        require(any(torch.count_nonzero(initial[key]).item() for key in extra
                    if initial[key].ndim == 2), "Encoder weights must not all be zero")
        state.update({key: initial[key].clone() for key in extra})
    elif method == "film":
        initial = module.state_dict()
        prefix = FIRST_WEIGHT.rsplit(".", 1)[0] + ".conditioner."
        extra = set(initial) - set(state)
        require(extra == {prefix + suffix for suffix in ("0.weight", "0.bias", "2.weight", "2.bias")},
                "Expected exactly four FiLM conditioner parameters")
        require({key[len(prefix):]: tuple(initial[key].shape) for key in extra} ==
                {"0.weight": (16, 2), "0.bias": (16,), "2.weight": (512, 16), "2.bias": (512,)},
                "Expected a 2->16->512 FiLM conditioner")
        require(all(torch.isfinite(initial[key]).all().item() for key in extra),
                "FiLM parameters must be finite")
        require(torch.count_nonzero(initial[prefix + "0.weight"]).item() > 0,
                "FiLM upstream conditioner must start random")
        require(all(torch.count_nonzero(initial[prefix + suffix]).item() == 0
                    for suffix in ("2.weight", "2.bias")),
                "FiLM head must start at zero for exact identity")
        require(initial[FIRST_WEIGHT].shape == state[FIRST_WEIGHT].shape == (256, 243),
                "FiLM state linear must retain only the 243 foundation columns")
        state.update({key: initial[key].clone() for key in extra})
    elif method in DYNAMICS_METHODS:
        from dynamics_policy import PROCESSOR, PROCESSOR_ALIAS
        # The processor's normalizer is already migrated above. Its remaining
        # tensors describe the fixed feature map, not random policy weights.
        processor = module.network_body.processors[0]
        features = {"method_tag": processor.method_tag}
        if processor.predictor is not None:
            features.update({"predictor." + key: value for key, value in processor.predictor.state_dict().items()})
        for prefix in (PROCESSOR, PROCESSOR_ALIAS):
            state.update({prefix + key: value for key, value in features.items()})
    return state


def architecture_metadata(method, actor, critic=None):
    actor_parameters = sum(parameter.numel() for parameter in actor.parameters())
    if method in DYNAMICS_METHODS:
        processor = actor.network_body.processors[0]
        require(processor.context_method == method, "Policy transform differs from metadata method")
        predictor_parameters = (0 if processor.predictor is None else
                                sum(p.numel() for p in processor.predictor.parameters()))
        counts = {}
        for name, network in (("actor", actor), ("critic", critic)):
            if network is not None:
                counts[name + "_trainable_parameters"] = sum(p.numel() for p in network.parameters()
                                                           if p.requires_grad)
                counts[name + "_frozen_parameters"] = sum(p.numel() for p in network.parameters()
                                                         if not p.requires_grad)
        direct = method in DIRECT_WORLD_METHODS
        first = actor.network_body._body_endoder.seq_layers[0]
        additional = 2 * (first.in_features - 249) * first.out_features
        return {
            "architecture": ("243 body + six stateless features" +
                             (" + two direct raw terrain inputs" if direct else "") +
                             f", transformed before normalization; MLP {first.in_features}->256x3; " + (
                                 "fixed analytic incline/traction proxies" if method == "traction" else
                                 "frozen zero-actuator actual/nominal context motion predictions "
                                 "encoded by three displacement PCs")),
            "actor_parameters": actor_parameters, **counts,
            **({"internal_observations": first.in_features} if direct else {}),
            **({"forecast_target": "45 hip-relative body displacement coordinates"}
               if method == "world-legacy600-raw" else
               {"forecast_target": "48 route-frame point displacement coordinates"}
               if method == "world-joints600-raw" else {}),
            "predictor_parameters_per_network": predictor_parameters,
            "additional_actor_critic_parameters": 2 * predictor_parameters + additional,
            "additional_trainable_actor_critic_parameters": additional,
        }
    if method == "film":
        from film import ADDITIONAL_ACTOR_CRITIC_PARAMETERS, has_film
        require(has_film(actor), "FiLM metadata requires an installed FiLM actor")
        first = actor.network_body._body_endoder.seq_layers[0]
        conditioner_parameters = sum(parameter.numel() for parameter in first.conditioner.parameters())
        removed_parameters = 256 * 249 - first.weight.numel()
        additional = 2 * (conditioner_parameters - removed_parameters)
        require(conditioner_parameters == 8752 and removed_parameters == 1536 and
                additional == ADDITIONAL_ACTOR_CRITIC_PARAMETERS == 14432,
                "FiLM capacity differs from the declared architecture")
        return {
            "architecture": ("Normalized 249 inputs; state-only 243->256x3 Swish backbone; "
                             "independent actor/critic 2->16(ELU)->512 FiLM conditioners; "
                             "(1+0.5*tanh(delta_gamma))*h+0.5*tanh(beta) before first Swish"),
            "actor_parameters": actor_parameters,
            "additional_actor_critic_parameters": additional,
            "conditioner_parameters_per_network": conditioner_parameters,
            "removed_input_parameters_per_network": removed_parameters,
        }
    return {
        "architecture": ("MLP 249->256x3; separate actor/critic 2->16(ELU)->6 encoders"
                         if method == "learned" else "MLP 249->256x3"),
        "actor_parameters": actor_parameters,
        "additional_actor_critic_parameters": 300 if method == "learned" else 0,
    }


def migration_adam(method, actor, critic, torch):
    if method in DYNAMICS_METHODS:
        from dynamics_policy import make_adam
        return make_adam(actor, critic, 0.0003)
    return torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=0.0003)


def prepare(args):
    torch = torch_setup("cpu", 0)
    source = Path(args.source).resolve()
    source_hash = sha256(source)
    original = load_checkpoint(source, torch)
    require(set(original) == {"Policy", "global_step", "Optimizer:critic", "Optimizer:value_optimizer"},
            "Unsupported checkpoint modules; refusing partial migration")
    old_policy = make_policy(243)
    old_critic = make_critic(old_policy)
    strict_load(old_policy.actor, original["Policy"])
    strict_load(old_critic, original["Optimizer:critic"])
    strict_load(old_policy.global_step, original["global_step"])
    policy = make_policy(249, method=args.method)
    critic = make_critic(policy)
    world_path = getattr(args, "world_model", None)
    require(bool(world_path) == (args.method in WORLD_METHODS),
            "Supply --world-model exactly for world predictor methods")
    model_metadata = {}
    if world_path:
        world_path = Path(world_path).resolve()
        model_digest = sha256(world_path)
        model_state = torch.load(world_path, map_location="cpu", weights_only=True)
        for module in (policy.actor, critic):
            strict_load(module.network_body.processors[0].predictor, model_state)
        require(sha256(world_path) == model_digest, "World-model weights changed during preparation")
        model_metadata = {"world_model": str(world_path), "world_model_sha256": model_digest}
    actor_state = prepared_module_state(original["Policy"], policy.actor, torch, args.method)
    critic_state = prepared_module_state(original["Optimizer:critic"], critic, torch, args.method)
    strict_load(policy.actor, actor_state)
    strict_load(critic, critic_state)
    policy.set_step(0)
    # Uniformly reset Adam for all groups, rather than leaving stale 243-wide moments.
    optimizer = migration_adam(args.method, policy.actor, critic, torch)
    optimizer_state = optimizer.state_dict()
    require(not optimizer_state["state"], "Fresh Adam unexpectedly contains moments")
    migrated = {"Policy": actor_state, "Optimizer:critic": critic_state,
                "global_step": policy.global_step.state_dict(),
                "Optimizer:value_optimizer": optimizer_state}
    optimizer.load_state_dict(migrated["Optimizer:value_optimizer"])
    output = fresh_directory(args.output)
    torch.save(migrated, output / "checkpoint.pt")
    require(sha256(source) == source_hash, "Source checkpoint changed during migration")
    save_json(output / "migration.json", {
        "method": args.method, "initialization_seed": 0,
        **architecture_metadata(args.method, policy.actor, critic), **model_metadata,
        "source": str(source), "source_sha256": source_hash,
        "checkpoint_sha256": sha256(output / "checkpoint.pt"),
        "old_observations": 243, "new_observations": 249,
        "new_input_weights": ("none; state weight remains exactly 256x243; zero FiLM head in actor AND critic"
                              if args.method == "film" else "zero in actor AND critic"),
        "global_step": 0,
        "normalizer": "old 243 entries and count exact; new mean=0, M2=count (unit variance)",
        "optimizer": ("fresh Adam, lr=0.0003, no moments; actor parameters then critic parameters"
                      + ("; excludes frozen predictor" if args.method in WORLD_METHODS else "")),
        "strict_actor_critic_load": True,
        "functional_equivalence": "not run; use check-migration",
    })
    print(output / "checkpoint.pt")


def check_encoder_update(policy, critic, optimizer, observations, source, torch):
    """Exercise both real networks in memory; never save the updated checkpoint."""
    encoders = {}
    for name, module in (("Policy", policy.actor), ("Optimizer:critic", critic)):
        encoders[name] = {key: parameter for key, parameter in module.named_parameters()
                          if key not in source[name]}
        require(len(encoders[name]) == 4, f"Missing encoder parameters in {name}")
    initial = {name: {key: parameter.detach().clone() for key, parameter in parameters.items()}
               for name, parameters in encoders.items()}
    first_gradients = {}
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        encoding, _ = policy.actor.network_body([observations])
        action_mean = policy.actor.action_model._get_dists(encoding, None).continuous.mean
        value = critic([observations])[0]["extrinsic"]
        if step == 0:
            action_target = action_mean.detach() + 0.5
            value_target = value.detach() + 0.5
        loss = (action_mean - action_target).square().mean() + (value - value_target).square().mean()
        require(torch.isfinite(loss).item(), "Nonfinite encoder regression loss")
        loss.backward()
        for name, parameters in encoders.items():
            require(all(parameter.grad is not None for parameter in parameters.values()),
                    f"Disconnected encoder in {name}")
            gradient = max(parameter.grad.abs().max().item() for parameter in parameters.values())
            require(math.isfinite(gradient), f"Nonfinite encoder gradient in {name}")
            if step == 0:
                require(gradient == 0, f"Initial zero fusion did not block encoder gradients in {name}")
                first_gradients[name] = gradient
            else:
                require(gradient > 0, f"Encoder gradient stayed zero after opening fusion in {name}")
        optimizer.step()
        if step == 0:
            for name, parameters in encoders.items():
                require(all(torch.equal(parameter, initial[name][key])
                            for key, parameter in parameters.items()),
                        f"Encoder unexpectedly changed through the initial zero gate in {name}")
    changes = {}
    for name, parameters in encoders.items():
        change = max((parameter.detach() - initial[name][key]).abs().max().item()
                     for key, parameter in parameters.items())
        require(math.isfinite(change) and change > 0, f"Encoder did not learn in {name}")
        changes[name] = change
    return {"optimizer_steps": 2, "loss": "actor mean and critic value squared target error",
            "first_step_encoder_max_abs_gradient": first_gradients,
            "encoder_max_abs_parameter_change": changes, "checkpoint_saved": False}


def check_film_update(policy, critic, optimizer, observations, torch):
    """Check the zero-head gradient gate through real actor/critic computations."""
    from film import has_film
    conditioners = {}
    for name, module in (("Policy", policy.actor), ("Optimizer:critic", critic)):
        require(has_film(module), f"Missing FiLM in {name}")
        first = module.network_body._body_endoder.seq_layers[0]
        require(tuple(first.weight.shape) == (256, 243) and first.weight.is_contiguous(),
                f"FiLM state weight is not a contiguous 256x243 matrix in {name}")
        conditioners[name] = {
            "upstream": dict(first.conditioner[0].named_parameters()),
            "head": dict(first.conditioner[2].named_parameters()),
        }
    parameter_ids = [{id(parameter) for group in layers.values() for parameter in group.values()}
                     for layers in conditioners.values()]
    require(parameter_ids[0].isdisjoint(parameter_ids[1]), "Actor and critic FiLM must be independent")
    optimizer_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    require(all(ids <= optimizer_ids for ids in parameter_ids), "Adam is missing FiLM parameters")
    initial = {
        name: {layer: {key: parameter.detach().clone() for key, parameter in parameters.items()}
               for layer, parameters in layers.items()}
        for name, layers in conditioners.items()
    }
    gradients, changes = [], []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        encoding, _ = policy.actor.network_body([observations])
        action_mean = policy.actor.action_model._get_dists(encoding, None).continuous.mean
        value = critic([observations])[0]["extrinsic"]
        if step == 0:
            action_target = action_mean.detach() + 0.5
            value_target = value.detach() + 0.5
        loss = (action_mean - action_target).square().mean() + (value - value_target).square().mean()
        require(torch.isfinite(loss).item(), "Nonfinite FiLM regression loss")
        loss.backward()
        step_gradients = {}
        for name, layers in conditioners.items():
            step_gradients[name] = {}
            for layer, parameters in layers.items():
                require(all(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                            for parameter in parameters.values()),
                        f"Disconnected or nonfinite FiLM gradient in {name}:{layer}")
                gradient = max(parameter.grad.abs().max().item() for parameter in parameters.values())
                if step == 0 and layer == "upstream":
                    require(gradient == 0, f"Zero FiLM head failed to block upstream gradients in {name}")
                else:
                    require(gradient > 0, f"FiLM gradient did not reach {name}:{layer} on step {step + 1}")
                step_gradients[name][layer] = gradient
        optimizer.step()
        step_changes = {}
        for name, layers in conditioners.items():
            step_changes[name] = {}
            for layer, parameters in layers.items():
                change = max((parameter.detach() - initial[name][layer][key]).abs().max().item()
                             for key, parameter in parameters.items())
                require(math.isfinite(change), f"Nonfinite FiLM update in {name}:{layer}")
                if step == 0 and layer == "upstream":
                    require(change == 0, f"Blocked upstream FiLM parameters changed in {name}")
                else:
                    require(change > 0, f"FiLM parameters did not learn in {name}:{layer}")
                step_changes[name][layer] = change
        gradients.append(step_gradients)
        changes.append(step_changes)
    return {
        "optimizer_steps": 2, "loss": "actor mean and critic value squared target error",
        "independent_actor_critic_conditioners": True,
        "max_abs_gradient_by_step": gradients,
        "max_abs_change_from_initial_by_step": changes,
        "first_step_zero_head_blocks_only_upstream": True,
        "second_step_both_layers_learn": True, "checkpoint_saved": False,
    }


def check_migration(args):
    """Explicit regression command; neither prepare nor config generation runs it."""
    torch = torch_setup("cpu", 0)
    require(args.samples > 0, "Sample count must be positive")
    source_hash, checkpoint_hash = sha256(args.source), sha256(args.checkpoint)
    source = load_checkpoint(args.source, torch)
    migrated = load_checkpoint(args.checkpoint, torch)
    old = make_policy(243)
    old_critic = make_critic(old)
    new = make_policy(249, method=args.method)
    new_critic = make_critic(new)
    if args.method in WORLD_METHODS:
        from dynamics_policy import shared_predictor_state
        # Reconstruct all expected tensors using just the canonical actor copy;
        # the checks below compare it to both aliases in both networks.
        embedded = shared_predictor_state(migrated)
        for module in (new.actor, new_critic):
            strict_load(module.network_body.processors[0].predictor, embedded)
    expected_states = {
        "Policy": prepared_module_state(source["Policy"], new.actor, torch, args.method),
        "Optimizer:critic": prepared_module_state(source["Optimizer:critic"], new_critic, torch, args.method),
    }
    strict_load(old.actor, source["Policy"])
    strict_load(new.actor, migrated["Policy"])
    strict_load(old_critic, source["Optimizer:critic"])
    strict_load(new_critic, migrated["Optimizer:critic"])
    for module in ("Policy", "Optimizer:critic"):
        expected = expected_states[module]
        require(set(expected) == set(migrated[module]), "Migration keys differ")
        for key, value in expected.items():
            require(torch.equal(value, migrated[module][key]), f"Migration differs at {module}:{key}")
    require(not migrated["Optimizer:value_optimizer"]["state"], "Adam moments were not reset")
    strict_load(new.global_step, migrated["global_step"])
    require(new.get_current_step() == 0, "New global step must be zero")
    optimizer = migration_adam(args.method, new.actor, new_critic, torch)
    if args.method in DYNAMICS_METHODS:
        require(optimizer.state_dict() == migrated["Optimizer:value_optimizer"],
                "Prepared optimizer differs from the original fresh PPO Adam group")
    optimizer.load_state_dict(migrated["Optimizer:value_optimizer"])
    prefix = NORMALIZERS[0]
    mean = source["Policy"][prefix + "running_mean"]
    std = torch.sqrt(source["Policy"][prefix + "running_variance"] /
                     source["Policy"][prefix + "normalization_steps"])
    observations = mean + torch.randn(args.samples, 243) * std
    context = torch.zeros(args.samples, 6)
    if args.method in DYNAMICS_METHODS:
        # Alternate two non-flat training-pool cells; units mirror Unity's
        # log(friction scale) and signed slope_degrees / 15 observation slots.
        context[::2, :2] = torch.tensor([math.log(0.65), -7 / 15])
        context[1::2, :2] = torch.tensor([math.log(1.35), 7 / 15])
    else:
        context[:, :2] = torch.randn(args.samples, 2)
    extended = torch.cat((observations, context), dim=1)
    with torch.inference_mode():
        old_encoding, _ = old.actor.network_body([observations])
        new_encoding, _ = new.actor.network_body([extended])
        old_dist = old.actor.action_model._get_dists(old_encoding, None).continuous
        new_dist = new.actor.action_model._get_dists(new_encoding, None).continuous
        old_value = old_critic([observations])[0]["extrinsic"]
        new_value = new_critic([extended])[0]["extrinsic"]
        differences = {}
        for name, left, right in (("action_mean", old_dist.mean, new_dist.mean),
                                  ("action_std", old_dist.std, new_dist.std),
                                  ("critic", old_value, new_value)):
            torch.testing.assert_close(left, right,
                                       rtol=0 if args.method == "film" else 1e-5,
                                       atol=0 if args.method == "film" else 1e-6)
            differences[name + "_max_abs_error"] = (left - right).abs().max().item()
    report = {"samples": args.samples, "seed": 0, "device": "cpu", "passed": True,
              "method": args.method, **architecture_metadata(args.method, new.actor, new_critic),
              "source_sha256": source_hash, "checkpoint_sha256": checkpoint_hash,
              "normalizer_and_weight_prefixes_exact": True, "optimizer_reset": True,
              "nonzero_raw_context": True, **differences}
    if args.method == "learned":
        report["encoder_update"] = check_encoder_update(
            new, new_critic, optimizer, extended, source, torch)
    elif args.method == "film":
        report["film_update"] = check_film_update(new, new_critic, optimizer, extended, torch)
    elif args.method in DYNAMICS_METHODS:
        from dynamics_policy import check_fixed_update
        report["fixed_feature_update"] = check_fixed_update(new.actor, new_critic, optimizer, extended)
    require(sha256(args.source) == source_hash and sha256(args.checkpoint) == checkpoint_hash,
            "Checkpoint files changed during regression")
    if args.output:
        save_json(Path(args.output).resolve(), report)
    print(json.dumps(report, indent=2))


def configs(args):
    import yaml
    checkpoint = Path(args.checkpoint).resolve()
    require(checkpoint.is_file(), f"Missing prepared checkpoint: {checkpoint}")
    identifier(args.run_prefix)
    require(args.steps > 0, "Training steps must be positive")
    require(args.keep_checkpoints > 0, "Checkpoint retention must be positive")
    require(len(args.methods) == len(set(args.methods)), "Duplicate methods")
    for method in ("learned", "film", *DYNAMICS_METHODS):
        require(method not in args.methods or args.methods == [method],
                f"{method} uses a different checkpoint architecture; generate it separately with --methods {method}")
    results = Path(args.results_dir).resolve()
    executable = Path(args.env).resolve()
    require(executable.is_file(), f"Missing Unity executable: {executable}")
    template = yaml.safe_load((ROOT / "config/ppo/WalkerContext.yaml").read_text())
    runs = []
    for method in args.methods:
        for seed in (0, 1, 2):
            run_id = f"{args.run_prefix}-{method}-s{seed}"
            require(not (results / run_id).exists(), f"Refusing existing training run: {results / run_id}")
            runs.append((method, seed, run_id))
    output = fresh_directory(args.output)
    (output / "route-csv").mkdir()
    manifest = []
    for index, (method, seed, run_id) in enumerate(runs):
        config = copy.deepcopy(template)
        trainer = config["behaviors"]["Walker"]
        if method in ("learned", "film"):
            trainer["trainer_type"] = method + "_ppo"
        elif method in DYNAMICS_METHODS:
            trainer["trainer_type"] = method.replace("-", "_") + "_ppo"
        trainer["init_path"] = str(checkpoint)
        trainer["max_steps"] = args.steps
        trainer["keep_checkpoints"] = args.keep_checkpoints
        trainer["checkpoint_interval"] = min(100000, args.steps)
        trainer["summary_freq"] = min(10000, args.steps)
        config["environment_parameters"]["context_mode"] = float(METHODS[method])
        config["environment_parameters"]["terrain_seed"] = float(seed)
        config["env_settings"] = {
            "env_path": str(executable), "seed": seed, "base_port": args.base_port + index * 10,
            "num_envs": 1, "num_areas": 1, "timeout_wait": args.timeout,
            "env_args": ["-batchmode", "-nographics", "--route-csv",
                         str(output / "route-csv" / (run_id + ".csv"))],
        }
        config["engine_settings"] = {"time_scale": args.time_scale, "no_graphics": True}
        config["torch_settings"] = {"device": args.device}
        path = output / (run_id + ".yaml")
        with path.open("x") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        launcher = ([sys.executable, str(HERE / (method + ".py"))] if method in ("learned", "film")
                    else [str(Path(sys.executable).parent / "mlagents-learn")])
        if method in DYNAMICS_METHODS:
            launcher = [sys.executable, str(HERE / "dynamics_policy.py")]
        command = launcher + [str(path), "--run-id", run_id, "--results-dir", str(results)]
        manifest.append({"run_id": run_id, "method": method, "context_mode": METHODS[method],
                         "train_seed": seed, "eval_seed": 1000 + seed, "additional_steps": args.steps,
                         "config": str(path), "command": command,
                         "checkpoint": str(results / run_id / "Walker/checkpoint.pt")})
    save_json(output / "runs.json", {"initial_checkpoint": str(checkpoint),
                                    "initial_sha256": sha256(checkpoint), "runs": manifest})
    with (output / "commands.sh").open("x") as stream:
        stream.write("#!/bin/sh\nset -eu\n")
        for run in manifest:
            stream.write(shlex.join(run["command"]) + "\n")
    print(output / "runs.json")


def load_cells(path):
    cells = json.loads(Path(path).read_text())
    require(isinstance(cells, list) and cells, "Cells must be a nonempty JSON list")
    names = set()
    for cell in cells:
        require(set(cell) == {"name", "split", "friction_scale", "slope_degrees"}, "Invalid cell keys")
        identifier(cell["name"])
        require(cell["name"] not in names, "Duplicate cell name")
        names.add(cell["name"])
        require(cell["split"] in ("nominal", "id", "ood"), "Unknown cell split")
        require(math.isfinite(cell["friction_scale"]) and cell["friction_scale"] > 0,
                "Friction scale must be positive and finite")
        require(math.isfinite(cell["slope_degrees"]), "Slope must be finite")
        if cell["split"] == "nominal":
            require(cell["friction_scale"] == 1 and cell["slope_degrees"] == 0,
                    "Nominal terrain must be (1, 0)")
    require(sum(cell["split"] == "nominal" for cell in cells) == 1, "Exactly one nominal cell required")
    return cells


def reported_context(cell, intervention):
    """Return counterfactual raw terrain inputs without changing physical parameters."""
    require(intervention in CONTEXT_INTERVENTIONS, f"Unknown context intervention: {intervention}")
    friction, slope = cell["friction_scale"], cell["slope_degrees"]
    if intervention == "neutral":
        return 1.0, 0.0
    if intervention in ("friction_mismatch", "joint_mismatch"):
        friction = 1.4 if friction <= 1.0 else 0.6
    if intervention in ("slope_mismatch", "joint_mismatch"):
        slope = -8.0 if slope >= 0.0 else 8.0
    return friction, slope


def encoded_context(method, friction_scale, slope_degrees):
    """Encode raw terrain inputs exactly as Unity does, before policy normalization."""
    import numpy as np
    context = np.zeros(6, dtype=np.float32)
    if METHODS[method] != 0:
        friction = np.log(friction_scale)
        context[:2] = [friction, slope_degrees / 15.0]
        if METHODS[method] == 2:
            angle = np.deg2rad(slope_degrees)
            sine, cosine_offset = np.sin(angle), np.cos(angle) - 1.0
            context[2:] = [sine, cosine_offset, friction * sine, friction * cosine_offset]
    return context


def apply_reported_context(observations, physical_context, replacement_context):
    """Validate original Unity observations, then replace only their context suffix.

    None leaves the original encoding byte-for-byte intact for the correct condition.
    """
    import numpy as np
    require(observations.ndim == 2 and observations.shape[1] == 249,
            "Expected 249-wide Unity observations")
    require(np.isfinite(observations).all(), "Nonfinite observation")
    require(np.allclose(observations[:, -6:], physical_context, rtol=1e-5, atol=1e-6),
            "Unity context does not match the requested physical terrain encoding")
    if replacement_context is not None:
        observations[:, -6:] = replacement_context


def validate_route_row(row):
    require(row["episode_protocol"] == EPISODE_PROTOCOL,
            f"Unity CSV requires episode_protocol={EPISODE_PROTOCOL}; rebuild the integrated environment")
    require(row["outcome"] in OUTCOMES + ("interrupted",), "Unknown route outcome")
    require(bool(row["agent"]) and int(row["episode"]) >= 0, "Invalid route episode identity")
    duration = float(row["seconds"])
    require(math.isfinite(duration) and duration >= 0, "Invalid episode duration")
    contacts = int(row["terminal_contacts"])
    contact_time = float(row["first_contact_seconds"])
    require(contacts >= 0 and math.isfinite(contact_time), "Invalid terminal contact diagnostics")
    require(math.isfinite(float(row["end_forward_speed"])), "Invalid terminal forward speed")
    if contacts:
        require(bool(row["first_fall_part"].strip()) and 0 <= contact_time <= duration + 0.0001,
                "Terminal contacts require a first fall part and an in-episode contact time")
        require(row["outcome"] in ("fall", "interrupted"),
                "Queued terminal contacts cannot end as success or timeout")
    else:
        require(not row["first_fall_part"] and contact_time == -1,
                "Contact-free episodes require empty first_fall_part and first_contact_seconds=-1")
    # The route also ends as a fall when hips drop below the route plane;
    # these genuine falls have no terminal contact and retain the empty/-1 sentinel.


class RouteReader:
    """Incrementally read only newline-terminated CSV records written by Unity."""
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = ""
        self.header = None
        self.rows = []
        self.seen = set()

    def update(self):
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            stream.seek(self.offset)
            text = stream.read()
            self.offset = stream.tell()
        text = self.pending + text
        lines = text.split("\n")
        self.pending = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            values = next(csv.reader([line]))
            if self.header is None:
                self.header = values
                require(len(values) == len(set(values)), "Duplicate Unity CSV column names")
                require(set(("agent", "episode", "outcome", "seconds", "forward_distance",
                             "target_distance", "target_speed", "friction_scale", "slope_degrees",
                             "context_mode", "friction_control", "ground_static_friction",
                             "ground_dynamic_friction", "body_friction", "friction_combine",
                             "slope_control", "ground_normal_x", "ground_normal_y", "ground_normal_z",
                             "terminal_contacts", "first_fall_part", "first_contact_seconds",
                             "end_forward_speed", "episode_protocol")).issubset(values),
                        "Unity CSV missing integrated deferred-contact protocol columns")
            else:
                require(len(values) == len(self.header), "Malformed completed CSV row")
                row = dict(zip(self.header, values))
                validate_route_row(row)
                key = (row["agent"], int(row["episode"]))
                require(key not in self.seen, f"Duplicate episode in route CSV: {key}")
                self.seen.add(key)
                self.rows.append(row)


def evaluate_cell(args, cell, output, checkpoint, *, decision_observer=None):
    import numpy as np
    require(args.observation_samples >= 0, "Observation sample count must be nonnegative")
    reported_friction, reported_slope = reported_context(cell, args.context_intervention)
    physical_context = encoded_context(args.method, cell["friction_scale"], cell["slope_degrees"])
    policy_context = encoded_context(args.method, reported_friction, reported_slope)
    samples = []
    sampled_count = 0
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
    torch = torch_setup(args.device, args.eval_seed)
    directory = fresh_directory(output / cell["name"])
    route_path = directory / "route-all.csv"
    reader = RouteReader(route_path)
    parameters = EnvironmentParametersChannel()
    values = {**ROUTE, "terrain_randomize": 0.0, "context_mode": float(METHODS[args.method]),
              "terrain_seed": float(args.eval_seed),
              "friction_scale": cell["friction_scale"], "slope_degrees": cell["slope_degrees"]}
    for name, value in values.items():
        parameters.set_float_parameter(name, float(value))
    engine = EngineConfigurationChannel()
    engine.set_configuration_parameters(width=84, height=84, quality_level=5,
                                        time_scale=args.time_scale, target_frame_rate=-1,
                                        capture_frame_rate=60)
    stats = StatsSideChannel()
    environment = None
    started = time.monotonic()
    steps = 0
    try:
        environment = UnityEnvironment(
            file_name=str(Path(args.env).resolve()), base_port=args.base_port, worker_id=0,
            seed=args.eval_seed, no_graphics=True, timeout_wait=args.timeout,
            side_channels=[parameters, engine, stats], log_folder=str(directory),
            additional_args=["-batchmode", "-nographics", "--route-csv", str(route_path)],
        )
        environment.reset()
        stats.get_and_reset_stats()
        names = list(environment.behavior_specs)
        require(len(names) == 1 and names[0].split("?")[0] == "Walker", f"Unexpected behaviors: {names}")
        behavior = names[0]
        policy = make_policy(249, args.eval_seed, args.action_mode == "deterministic",
                             environment.behavior_specs[behavior], method=args.method)
        strict_load(policy.actor, checkpoint["Policy"])
        policy.actor.eval()
        policy.actor.requires_grad_(False)
        frozen = {key: value.detach().clone() for key, value in policy.actor.state_dict().items()}
        # Policy construction consumes RNG; reset for a consistent per-cell action stream.
        torch.manual_seed(args.eval_seed)
        processed = 0
        completed = []
        replacement_context = None if args.context_intervention == "correct" else policy_context
        while len(completed) < args.episodes:
            require(steps < args.max_env_steps and time.monotonic() - started < args.max_seconds,
                    f"Evaluation limit reached with {len(completed)}/{args.episodes} completed episodes")
            decision, terminal = environment.get_steps(behavior)
            if decision_observer is not None:
                decision_observer(policy, decision, terminal)
            if len(decision):
                if (sampled_count < args.observation_samples and
                        steps % OBSERVATION_SAMPLE_STRIDE == 0):
                    batch = decision.obs[0][:args.observation_samples - sampled_count].copy()
                    samples.append(batch)
                    sampled_count += len(batch)
                apply_reported_context(decision.obs[0], physical_context, replacement_context)
                with torch.inference_mode():
                    action_info = policy.get_action(decision)
                # PPO sends clamp(sample, -3, 3) / 3, not the raw Gaussian action.
                environment.set_actions(behavior, action_info.env_action)
            environment.step()
            # Receive the standard Unity stats channel without retaining every step;
            # route CSV records remain the source of evaluation outcomes.
            stats.get_and_reset_stats()
            steps += 1
            reader.update()
            for row in reader.rows[processed:]:
                if row["outcome"] == "interrupted":
                    continue
                for field, expected in (("friction_scale", cell["friction_scale"]),
                                        ("slope_degrees", cell["slope_degrees"]),
                                        ("context_mode", METHODS[args.method]),
                                        ("target_distance", 6.0), ("target_speed", 2.0)):
                    require(math.isclose(float(row[field]), expected, rel_tol=0, abs_tol=0.0001),
                            f"Unexpected {field}: {row[field]}, expected {expected}")
                completed.append(row)
            processed = len(reader.rows)
        selected = completed[:args.episodes]
        for key, value in policy.actor.state_dict().items():
            require(torch.equal(value, frozen[key]), f"Frozen policy state changed: {key}")
    finally:
        if environment is not None:
            environment.close()
    reader.update()
    counts = collections.Counter(row["outcome"] for row in selected)
    save_csv(directory / "episodes.csv", selected)
    if samples:
        np.savez_compressed(directory / "observations.npz", observations=np.concatenate(samples))
    report = {**cell, "episodes": len(selected), "success": counts["success"],
              "fall": counts["fall"], "timeout": counts["timeout"],
              "context_intervention": args.context_intervention,
              "physical_context": physical_context.tolist(),
              "reported_context": policy_context.tolist(),
              "reported_friction_scale": reported_friction, "reported_slope_degrees": reported_slope,
              "observation_samples_requested": args.observation_samples,
              "observation_samples_recorded": sampled_count,
              "observation_sample_stride": OBSERVATION_SAMPLE_STRIDE,
              "success_rate": counts["success"] / len(selected),
              "all_logged_rows": len(reader.rows),
              "interrupted_rows_excluded": sum(r["outcome"] == "interrupted" for r in reader.rows),
              "zero_duration_rows_included": sum(float(r["seconds"]) == 0 for r in selected),
              "selection": "first N complete success/fall/timeout records in CSV order, including zero duration",
              "episode_selection": EPISODE_SELECTION, "episode_protocol": EPISODE_PROTOCOL,
              "env_steps": steps, "wall_seconds": time.monotonic() - started,
              "frozen_state_unchanged": True, "environment_parameters": values}
    save_json(directory / "summary.json", report)
    print(json.dumps({"cell": cell["name"], "episodes": len(selected), "counts": dict(counts)}), flush=True)
    return report


def evaluate(args):
    identifier(args.run_id)
    require(args.episodes > 0, "Episode count must be positive")
    require(args.observation_samples >= 0, "Observation sample count must be nonnegative")
    require(args.context_intervention in CONTEXT_INTERVENTIONS, "Unknown context intervention")
    require(args.eval_seed >= 0 and args.train_seed >= 0, "Seeds must be nonnegative")
    cells = load_cells(args.cells)
    checkpoint_path = Path(args.checkpoint).resolve()
    torch = torch_setup(args.device, args.eval_seed)
    checkpoint = load_checkpoint(checkpoint_path, torch)
    # Strict validation before starting Unity; also rejects a 243-wide checkpoint.
    policy = make_policy(249, method=args.method)
    strict_load(policy.actor, checkpoint["Policy"])
    fingerprint = runtime_fingerprint(args.env)
    output = fresh_directory(Path(args.output) / args.run_id)
    metadata = {"run_id": args.run_id, "method": args.method, "context_mode": METHODS[args.method],
                "context_intervention": args.context_intervention,
                "observation_samples_requested": args.observation_samples,
                "observation_sample_stride": OBSERVATION_SAMPLE_STRIDE,
                **architecture_metadata(args.method, policy.actor),
                "train_seed": args.train_seed, "eval_seed": args.eval_seed,
                "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
                "env": str(Path(args.env).resolve()), **fingerprint,
                "action_mode": args.action_mode, "device": args.device, "base_port": args.base_port,
                "episodes_per_cell": args.episodes, "grid": cells,
                "normalization": "frozen; no calls to update_normalization",
                "oracle_context": METHODS[args.method] != 0, "time_scale": args.time_scale,
                "capture_frame_rate": 60, "episode_selection": EPISODE_SELECTION,
                "episode_protocol": EPISODE_PROTOCOL}
    save_json(output / "evaluation.json", metadata)
    reports = [evaluate_cell(args, cell, output, checkpoint) for cell in cells]
    save_json(output / "summary.json", {**metadata, "cells": reports})
    save_csv(output / "cells.csv", [{key: row[key] for key in
             ("name", "split", "friction_scale", "slope_degrees", "episodes", "success",
              "fall", "timeout", "success_rate")} for row in reports])


def summarize(args):
    runs = [json.loads((Path(path) / "summary.json").read_text()) for path in args.runs]
    require(bool(runs), "No evaluation runs")
    reference = runs[0]
    intervention = reference.get("context_intervention", "correct")
    require(intervention in CONTEXT_INTERVENTIONS, "Unknown context intervention")
    reference_fingerprint = effective_runtime_fingerprint(reference)
    seen = set()
    seed_rows, cell_rows = [], []
    eval_seeds = {}
    for run in runs:
        require(run.get("context_intervention", "correct") == intervention,
                "Incomparable evaluation context_intervention")
        key = (run["method"], run["train_seed"])
        require(key not in seen, f"Duplicate training replicate: {key}")
        seen.add(key)
        for field in ("grid", "action_mode", "episodes_per_cell", "time_scale",
                      "capture_frame_rate", "episode_selection", "device"):
            require(run[field] == reference[field], f"Incomparable evaluation {field}")
        require(run.get("episode_protocol") == reference.get("episode_protocol"),
                "Incomparable evaluation episode_protocol")
        require(effective_runtime_fingerprint(run) == reference_fingerprint,
                "Incomparable runtime build fingerprints (historical executable-only and runtime digests cannot mix)")
        seed = run["train_seed"]
        require(seed not in eval_seeds or eval_seeds[seed] == run["eval_seed"],
                "Methods must use paired evaluation seeds")
        eval_seeds[seed] = run["eval_seed"]
        require(len(run["cells"]) == len(run["grid"]), "Incomplete evaluation grid")
        for cell in run["cells"]:
            require(cell.get("context_intervention", "correct") == intervention,
                    "Incomparable cell context_intervention")
            require(cell["episodes"] == run["episodes_per_cell"] and
                    sum(cell[outcome] for outcome in OUTCOMES) == cell["episodes"],
                    "Incomplete or inconsistent episode counts")
        nominal = next(cell["success_rate"] for cell in run["cells"] if cell["split"] == "nominal")
        for split in ("nominal", "id", "ood"):
            subset = [cell for cell in run["cells"] if cell["split"] == split]
            if not subset:
                continue
            success = statistics.mean(cell["success_rate"] for cell in subset)
            seed_rows.append({"method": run["method"], "train_seed": seed,
                              "context_intervention": intervention,
                              "eval_seed": run["eval_seed"], "split": split, "cells": len(subset),
                              "episodes": sum(cell["episodes"] for cell in subset),
                              "nominal_success_rate": nominal, "success_rate": success,
                              "success_percent": 100 * success, "delta_pp": 100 * (nominal - success)})
        for cell in run["cells"]:
            cell_rows.append({"method": run["method"], "train_seed": seed, "cell": cell["name"],
                              "context_intervention": intervention,
                              "split": cell["split"], "episodes": cell["episodes"],
                              "success_rate": cell["success_rate"],
                              "delta_pp": 100 * (nominal - cell["success_rate"])})
    seed_sets = [{seed for method, seed in seen if method == name} for name in sorted({m for m, _ in seen})]
    require(all(seeds == seed_sets[0] for seeds in seed_sets), "Methods have unequal training-seed sets")

    def aggregate(rows, group_key):
        groups = collections.defaultdict(list)
        for row in rows:
            groups[(row["method"], row[group_key])].append(row)
        aggregated = []
        for (method, group), values in sorted(groups.items()):
            success = [100 * row["success_rate"] for row in values]
            drop = [row["delta_pp"] for row in values]
            aggregated.append({"method": method, group_key: group, "training_seeds": len(values),
                               "context_intervention": intervention,
                               "episodes": sum(row["episodes"] for row in values),
                               "mean_success_percent": statistics.mean(success),
                               "std_success_pp": statistics.stdev(success) if len(values) > 1 else None,
                               "mean_delta_pp": statistics.mean(drop),
                               "std_delta_pp": statistics.stdev(drop) if len(values) > 1 else None})
        return aggregated

    aggregate_rows = aggregate(seed_rows, "split")
    aggregate_cells = aggregate(cell_rows, "cell")
    output = fresh_directory(args.output)
    save_csv(output / "seeds.csv", seed_rows)
    save_csv(output / "aggregate.csv", aggregate_rows)
    save_csv(output / "cells-by-seed.csv", cell_rows)
    save_csv(output / "cells-aggregate.csv", aggregate_cells)
    save_json(output / "summary.json", {
        "inputs": [str(Path(path).resolve()) for path in args.runs],
        "context_intervention": intervention,
        "definition": "delta_pp = 100 * (nominal_success_rate - shifted_success_rate); positive is worse",
        "aggregation": "equal weight per cell within each training seed; sample SD across training seeds (ddof=1)",
        "episodes_are_not_training_replicates": True, "action_mode": reference["action_mode"],
        "episode_selection": reference["episode_selection"],
        "episode_protocol": reference.get("episode_protocol"),
        "environment_provenance": {"level": reference_fingerprint[0],
                                   "sha256": reference_fingerprint[1]},
        "architectures": [
            {"method": run["method"], "train_seed": run["train_seed"],
             "architecture": run.get("architecture", "legacy MLP 249->256x3"),
             "actor_parameters": run.get("actor_parameters"),
             "additional_actor_critic_parameters": run.get("additional_actor_critic_parameters", 0)}
            for run in runs],
        "capacity_note": ("Learned adds 300 actor+critic parameters; FiLM adds 14432 relative to "
                          "the baseline 249-input network (8752 conditioner parameters minus "
                          "1536 removed input weights per network). Physical evaluation protocol "
                          "is matched, model capacity is not."
                          if any(run["method"] == "film" for run in runs)
                          else ("Learned adds 300 actor+critic parameters; physical evaluation protocol "
                                "is matched, model capacity is not."
                                if any(run["method"] == "learned" for run in runs)
                                else "Legacy methods use the same model architecture.")),
        "seeds": seed_rows, "aggregate": aggregate_rows, "cells": aggregate_cells,
    })
    print(output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="Strict 243->249 migration; reset Adam and steps")
    command.add_argument("--source", required=True)
    command.add_argument("--method", choices=list(METHODS), default="none")
    command.add_argument("--world-model", help="Plain frozen predictor state_dict (required for world methods)")
    command.add_argument("--output", required=True, help="New directory containing checkpoint.pt")
    command.set_defaults(func=prepare)
    command = commands.add_parser("check-migration", help="Distribution/critic identity; learned and film also check two-step conditioner learning")
    command.add_argument("--source", required=True)
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--method", choices=list(METHODS), default="none")
    command.add_argument("--samples", type=int, default=128)
    command.add_argument("--output", help="New JSON report file")
    command.set_defaults(func=check_migration)
    command = commands.add_parser("configs", help="Generate selected methods x 3 seeds (default: none raw interaction)")
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(DEFAULT_METHODS),
                         help="Generate each custom trainer separately with its own prepared checkpoint")
    command.add_argument("--output", required=True, help="New configuration directory")
    command.add_argument("--results-dir", required=True)
    command.add_argument("--run-prefix", required=True)
    command.add_argument("--env", required=True)
    command.add_argument("--steps", type=int, default=200000)
    command.add_argument("--keep-checkpoints", type=int, default=2)
    command.add_argument("--base-port", type=int, required=True)
    command.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    command.add_argument("--time-scale", type=float, default=20)
    command.add_argument("--timeout", type=int, default=120)
    command.set_defaults(func=configs)
    command = commands.add_parser("eval", help="Frozen TorchPolicy; separate Unity process per terrain cell")
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--env", required=True)
    command.add_argument("--output", required=True, help="Parent directory; run-id subdirectory must not exist")
    command.add_argument("--run-id", required=True)
    command.add_argument("--method", choices=list(METHODS), required=True)
    command.add_argument("--train-seed", type=int, required=True)
    command.add_argument("--eval-seed", type=int, required=True, help="Use 1000+train-seed across all methods")
    command.add_argument("--cells", default=str(HERE / "cells.json"))
    command.add_argument("--episodes", type=int, default=50)
    command.add_argument("--context-intervention", choices=CONTEXT_INTERVENTIONS, default="correct",
                         help="Replace only policy context inputs; physical terrain stays unchanged")
    command.add_argument("--observation-samples", type=int, default=0,
                         help="Maximum raw pre-intervention observations per cell, sampled every 5 environment steps")
    command.add_argument("--action-mode", choices=("stochastic", "deterministic"), default="stochastic")
    command.add_argument("--device", default="cpu")
    command.add_argument("--base-port", type=int, required=True)
    command.add_argument("--time-scale", type=float, default=20)
    command.add_argument("--timeout", type=int, default=120)
    command.add_argument("--max-env-steps", type=int, default=1000000)
    command.add_argument("--max-seconds", type=float, default=3600)
    command.set_defaults(func=evaluate)
    command = commands.add_parser("summarize", help="Aggregate paired seed-level success/drop with sample SD")
    command.add_argument("--runs", nargs="+", required=True, help="Completed evaluation run directories")
    command.add_argument("--output", required=True, help="New summary directory")
    command.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
