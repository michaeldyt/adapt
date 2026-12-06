"""Check action composition and PPO likelihoods against the release checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from learn import ResidualActor, torch
from mlagents.trainers.settings import NetworkSettings
from mlagents_envs.base_env import ActionSpec, DimensionProperty, ObservationSpec, ObservationType

from run import CHECKPOINT, HERE, ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--foundation", type=Path, default=CHECKPOINT)
parser.add_argument("--dynamics-context", action="store_true")
parser.add_argument("--run", help="A trained residual run to verify against its ONNX export")
args = parser.parse_args()

metadata = json.loads((HERE / "runs" / args.run / "run.json").read_text()) if args.run else {}
checkpoint = Path(metadata["foundation"]) if args.run else args.foundation
context_size = 8 if args.dynamics_context or metadata.get("dynamics_context") else 3
specs = [ObservationSpec((size,), (DimensionProperty.NONE,), ObservationType.DEFAULT, name)
         for size, name in ((243, "VectorSensor"), (context_size, "WalkerTerrainContext"))]
settings = NetworkSettings(normalize=True, hidden_units=128, num_layers=2)
actor = ResidualActor(specs, settings, ActionSpec.create_continuous(39), checkpoint, 0)
inputs = [torch.randn(10, 243), torch.randn(10, context_size)]
before = {key: value.clone() for key, value in actor.foundation.state_dict().items()}
with torch.no_grad():
    assert torch.equal(actor.base_action(inputs), actor.base_action([inputs[0], inputs[1] + 1]))
    latent, result, _ = actor.get_action_and_stats(inputs)
assert torch.equal(torch.from_numpy(result["env_action"].continuous), actor.base_action(inputs))
old = result["log_probs"].continuous_tensor
new = actor.get_stats(inputs, latent)["log_probs"].continuous_tensor
torch.testing.assert_close(new, old)
assert not {id(p) for p in actor.parameters()} & {id(p) for p in actor.foundation.parameters()}
actor.alpha = 0.1
base = actor.base_action(inputs)
fixed = torch.zeros_like(base)
fixed[:, 0] = 1
composed = actor.compose(base, fixed)
torch.testing.assert_close(composed[:, 1:], base[:, 1:])
assert torch.any(composed[:, 0] != base[:, 0])
assert (composed - base).abs().max() <= 0.100001
optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
residual_before = actor.action_model._continuous_distribution.mu.weight.detach().clone()
(-new.mean()).backward()
optimizer.step()
assert not torch.equal(residual_before, actor.action_model._continuous_distribution.mu.weight)
for key, value in actor.foundation.state_dict().items():
    assert torch.equal(value, before[key]), key
saved_actor = ResidualActor(specs, settings, ActionSpec.create_continuous(39), checkpoint, 0.1)
saved_actor.load_state_dict(actor.state_dict(), strict=True)
torch.testing.assert_close(saved_actor(inputs)[4], actor(inputs)[4])
print("PASS: zero residual, single-channel correction, PPO likelihood, frozen parameters and buffers, reload parity")

if args.run:
    path = ROOT / "results" / args.run
    trained = ResidualActor(specs, settings, ActionSpec.create_continuous(39),
                            checkpoint, metadata["alpha"])
    weights = torch.load(path / "Walker/checkpoint.pt", map_location="cpu", weights_only=True)
    trained.load_state_dict(weights["Policy"], strict=True)
    with torch.no_grad():
        expected = trained(inputs)[4].numpy()
    model = onnx.load(path / "Walker.onnx")
    onnx.checker.check_model(model)
    actual = ReferenceEvaluator(model).run(
        ["deterministic_continuous_actions"],
        {"obs_0": inputs[0].numpy(), "obs_1": inputs[1].numpy()},
    )[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    print(f"PASS: trained checkpoint reload and ONNX agree, max error {np.max(np.abs(actual - expected)):.2g}")
