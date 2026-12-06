"""Run a local Unity Editor experiment and archive its completed route episodes."""
import argparse
import uuid
import hashlib
import platform
from collections import defaultdict
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EDITOR = Path("E:/Unity/Editor/Editor/Unity.exe") if os.name == "nt" else Path("/Applications/Unity/Hub/Editor/6000.0.77f1/Unity.app/Contents/MacOS/Unity")
MASS_GROUPS = ("left_arm", "right_arm", "left_leg", "right_leg")
TERRAIN_OBSERVATIONS = ["slope_degrees/20", "ground_static_friction", "ground_dynamic_friction"]
DYNAMICS_OBSERVATIONS = ["damper_scale-1", *[f"({group}_mass_scale-1)/0.25" for group in MASS_GROUPS]]
CHECKPOINT = ROOT.parent / "cs462-project/results/flat-foundation-v1/Walker/checkpoint.pt"


def stop(process, sig):
    if process.poll() is None:
        if os.name == "nt":
            cleanup = subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                                     capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            if cleanup.returncode and process.poll() is None:
                raise RuntimeError(f'Could not stop process tree {process.pid}: {cleanup.stderr!r}')
        else:
            process.send_signal(sig)
        try:
            process.wait(timeout=25)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("frozen", "train", "evaluate"))
    parser.add_argument("terrain", help="Fixed-route Walker terrain YAML with friction control, e.g. WalkerGripControl")
    parser.add_argument("--method", choices=("residual", "blind", "finetune"), default="residual")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--from-run")
    parser.add_argument('--from-step', type=int)
    parser.add_argument('--keep-checkpoints', type=int)
    parser.add_argument("--resume-from", help="Copy a training checkpoint into a new run, preserving optimizer and total steps")
    parser.add_argument("--checkpoint-interval", type=int, default=100000)
    parser.add_argument("--flat-probability", type=float, default=0,
                        help="Training probability of sampling the standard flat condition")
    parser.add_argument("--force-scale", type=float, default=1.0)
    parser.add_argument("--damper-scale", type=float, default=1.0)
    parser.add_argument("--dynamics-context", action="store_true",
                        help="Append applied drive damping and four limb mass multipliers to the policy context")
    parser.add_argument("--left-leg-only", action="store_true", help="Apply --mass-range to the left leg alone")
    parser.add_argument("--damper-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Sample an independent drive damper multiplier per episode (training only)")
    parser.add_argument("--mass-scale", type=float, nargs=4, default=[1.0] * 4,
                        metavar=("LEFT_ARM", "RIGHT_ARM", "LEFT_LEG", "RIGHT_LEG"))
    parser.add_argument("--mass-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Sample each of the four limb mass multipliers independently (training only)")
    parser.add_argument("--slope", type=float, help="Fixed applied slope in degrees")
    parser.add_argument("--slope-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--friction-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--friction", type=float, help="Override the terrain ground friction")
    parser.add_argument("--editor", type=Path, default=EDITOR)
    parser.add_argument("--foundation", type=Path, default=CHECKPOINT)
    parser.add_argument("--sampler", choices=("uniform", "plr", "plr-sharp", "group-plr", "mix-plr", "frontier", "weak-region", "weak-region-4d"), default="uniform")
    parser.add_argument("--joint-pool", action="store_true", help="Uniform over frozen64 joint training conditions")
    parser.add_argument("--test-case", type=int, choices=range(16), help="Locked joint held-out condition; evaluation only")
    parser.add_argument("--prepare-only", action="store_true", help="Validate and archive commands without launching Unity")
    parser.add_argument('--terrain-pool', action='store_true', help='Use the separate slope/friction training pool')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--terrain-band', action='store_true', help='Use the separate calibrated +5 to +7 degree pool')
    parser.add_argument('--left-leg-band', action='store_true', help='Use calibrated terrain with varying left-leg mass')
    parser.add_argument('--bilateral-band', action='store_true', help='Calibrated terrain with two leg masses')
    args = parser.parse_args()
    if args.left_leg_band or args.bilateral_band:
        if args.terrain_band or (args.left_leg_band and args.bilateral_band):
            parser.error('Select one calibrated pool')
        args.terrain_band = True
    if args.left_leg_only and (not args.mass_range or args.joint_pool or args.terrain_pool or args.terrain_band or args.resume_from):
        parser.error("--left-leg-only requires standalone --mass-range training")
    if args.sampler == 'weak-region' and not args.terrain_band:
        parser.error('weak-region uses the calibrated two-factor training pool')
    if args.sampler == 'weak-region-4d' and not args.bilateral_band:
        parser.error('weak-region-4d requires --bilateral-band')
    if args.terrain_band:
        if args.terrain_pool:
            parser.error('Select only one terrain pool')
        args.terrain_pool = True
    if args.device != 'cpu' and args.mode != 'train':
        parser.error('Evaluation uses CPU for comparability')
    if args.terrain_pool:
        if args.joint_pool or args.sampler == 'group-plr' or args.resume_from:
            parser.error('Terrain-only pool cannot use four-factor pool/groups or resume')
        args.joint_pool = True
    pool_file = ROOT / 'Project/Assets/ML-Agents/Examples/Walker/Resources' / ('WalkerTerrainTrainV1.json' if args.terrain_pool else 'WalkerJointTrainV1.json')
    if args.terrain_pool:
        from terrain_pools import train_asset, left_leg_asset
        if args.terrain_band:
            pool_file = pool_file.with_name('WalkerTerrainBandV1.json')
        if args.left_leg_band:
            pool_file = pool_file.with_name('WalkerLeftLegBandV1.json')
        expected_pool = left_leg_asset() if args.left_leg_band else train_asset(args.terrain_band)
        if args.bilateral_band:
            from terrain_pools import bilateral_asset
            pool_file = pool_file.with_name('WalkerBilateralBandV2.json')
            expected_pool = bilateral_asset()
        if json.loads(pool_file.read_text()) != expected_pool:
            parser.error('Terrain-only training pool differs from locked design')
    if args.from_step is not None and (args.mode != 'evaluate' or not args.from_run or args.from_step <= 0):
        parser.error('from-step requires evaluation with a source training run')
    if args.keep_checkpoints is not None and (args.mode != 'train' or args.keep_checkpoints < 1):
        parser.error('keep-checkpoints requires training and a positive count')
    if args.sampler != "uniform" and (not args.joint_pool or args.mode != "train" or args.resume_from or args.from_run):
        parser.error("PLR requires fresh joint-pool training; sampler resume is unsupported")
    if args.joint_pool or args.test_case is not None:
        manifest = json.loads((HERE / "joint-pools-manifest.json").read_text())
        if args.sampler in ("group-plr", "mix-plr"):
            manifest.update(json.loads((HERE / "joint-groups-manifest.json").read_text()))
        for name, expected in manifest.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                parser.error("Joint pool hash mismatch")
        if args.flat_probability or args.slope is not None or args.friction is not None or args.slope_range or args.friction_range or args.damper_range or args.mass_range or args.damper_scale != 1 or args.mass_scale != [1.0]*4:
            parser.error("Joint pool/test-case cannot accompany individual condition overrides")
        if args.joint_pool:
            if args.mode != "train" or args.test_case is not None:
                parser.error("joint-pool requires training and cannot use test cases")
            args.slope_range = [5,7] if args.terrain_band else [-5,5]
            args.friction_range = [.15,.45] if args.terrain_band else [.15,.6]
            if not args.terrain_pool:
                args.damper_range = [1,1.8]
                args.mass_range = [.75,1.25]
        else:
            if args.mode == "train":
                parser.error("Never train on held-out cases")
            level = json.loads((HERE / "joint-heldout-v1.json").read_text())["levels"][args.test_case]
            args.slope, args.friction, args.damper_scale, *args.mass_scale = level["values"]
    expected_hash = "36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128"
    if not args.foundation.is_file() or hashlib.sha256(args.foundation.read_bytes()).hexdigest() != expected_hash:
        parser.error("Foundation checkpoint missing or hash differs from RECIPE v2.1")
    if not args.editor.is_file():
        parser.error("Unity Editor executable missing; pass --editor")

    if not 0 < args.force_scale <= 1 or not 0 <= args.damper_scale <= 16:
        parser.error("force scale in (0,1], damper scale in [0,16]")
    if args.dynamics_context and args.method == "finetune":
        parser.error("dynamics context requires residual or blind")
    for name, bounds, fixed, low, high in (
        ("damper", args.damper_range, [args.damper_scale], 0, 16),
        ("mass", args.mass_range, args.mass_scale, 0.25, 4),
    ):
        if not all(low <= value <= high for value in fixed):
            parser.error(f"{name} scale must be in [{low}, {high}]")
        if bounds is not None and (
            args.mode != "train" or fixed != [1.0] * len(fixed) or
            not low <= bounds[0] <= bounds[1] <= high
        ):
            parser.error(f"{name} range requires train, default fixed scales and MIN <= MAX in [{low}, {high}]")
    if not 0 <= args.flat_probability <= 1 or (args.mode != "train" and args.flat_probability):
        parser.error("flat probability in [0, 1] is available for training only")
    if args.resume_from and (args.mode != "train" or args.from_run):
        parser.error("resume-from requires train and cannot accompany from-run")
    if args.checkpoint_interval <= 0:
        parser.error("checkpoint interval must be positive")
    if args.mode == "frozen" and args.method != "residual":
        parser.error("frozen uses zero-amplitude residual mode for exact parity")
    if args.mode == "evaluate" and not args.from_run:
        parser.error("evaluate requires --from-run")
    if args.steps <= 0 or args.episodes <= 0 or not 0 <= args.alpha <= 1:
        parser.error("steps and episodes must be positive, alpha must be in [0, 1]")
    if args.mode != "train" and args.episodes % 10:
        parser.error("evaluation episodes must be divisible by the 10 Walker instances")
    if args.friction is not None and not 0 <= args.friction <= 1:
        parser.error("friction must be in [0, 1]")
    if Path(args.terrain).name != args.terrain:
        parser.error("terrain must be a YAML stem")
    for name, fixed, bounds, lower, upper in (
        ("slope", args.slope, args.slope_range, -20, 20),
        ("friction", args.friction, args.friction_range, 0, 1),
    ):
        if fixed is not None and not lower <= fixed <= upper:
            parser.error(f"Invalid {name}")
        if bounds is not None and (args.mode != "train" or fixed is not None or
                                   not lower <= bounds[0] <= bounds[1] <= upper or args.flat_probability):
            parser.error(f"{name} range requires train, finite ordered bounds, no fixed override or flat mixture")
    terrain_id = args.terrain if args.friction is None else f"{args.terrain}-mu{args.friction:g}"
    if args.flat_probability:
        terrain_id += f"-flat{args.flat_probability:g}"
    mode_id = args.mode if args.method == "residual" else f"{args.mode}-{args.method}"
    run_id = f"{mode_id}-{terrain_id}-{args.seed}-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}"
    output = HERE / "runs" / run_id
    config = yaml.safe_load((ROOT / f"config/ppo/{args.terrain}.yaml").read_text())
    parameters = config.get("environment_parameters", {})
    if parameters.get("fixed_route") != 1 or parameters.get("friction_control") != 1 or "ground_friction" not in parameters:
        parser.error("terrain must configure a fixed route and explicit ground friction")
    if args.friction is not None:
        parameters["ground_friction"] = args.friction
    if args.slope is not None:
        parameters.update(slope_degrees=args.slope, slope_control=1.0)
    if args.slope_range:
        parameters.update(slope_degrees_min=args.slope_range[0], slope_degrees_max=args.slope_range[1], slope_control=1.0)
    if args.friction_range:
        parameters.update(ground_friction_min=args.friction_range[0], ground_friction_max=args.friction_range[1])
    if args.flat_probability:
        parameters = config["environment_parameters"]
        parameters.update(residual_flat_probability=args.flat_probability, residual_terrain_seed=float(args.seed))
    parameters["joint_pool"] = ({"uniform": 1.0, "plr": 2.0, "plr-sharp": 2.0, "group-plr": 3.0, "mix-plr": 4.0, "frontier": 5.0, "weak-region": 6.0, "weak-region-4d": 7.0}[args.sampler]) if args.joint_pool else 0.0
    if args.sampler == 'plr-sharp':
        parameters['plr_inverse_temperature'] = 10.0
    parameters.update(walker_force_scale=args.force_scale, walker_damper_scale=args.damper_scale)
    if args.terrain_pool:
        parameters['terrain_pool_v1'] = 2.0 if args.terrain_band else 1.0
        if args.left_leg_band:
            parameters['terrain_pool_v1'] = 3.0
        if args.bilateral_band:
            parameters['terrain_pool_v1'] = 4.0
    dynamics_conditions = {"damper_scale": args.damper_range or [args.damper_scale] * 2}
    for group, scale in zip(MASS_GROUPS, args.mass_scale):
        parameters[f"walker_{group}_mass"] = scale
        bounds = args.mass_range if not args.left_leg_only or group == "left_leg" else None
        dynamics_conditions[f"{group}_mass_scale"] = bounds or [scale] * 2
        if bounds:
            parameters[f"walker_{group}_mass_min"], parameters[f"walker_{group}_mass_max"] = bounds
    if args.left_leg_band:
        dynamics_conditions['left_leg_mass_scale'] = [.8, 1.2]
    if args.bilateral_band:
        for leg in ('left_leg', 'right_leg'):
            dynamics_conditions[f'{leg}_mass_scale'] = [.8, 1.2]
    if args.damper_range:
        parameters["walker_damper_scale_min"], parameters["walker_damper_scale_max"] = args.damper_range
    parameters["walker_dynamics_seed"] = args.seed
    plr_directory = None
    if args.sampler in ("plr", "plr-sharp", "group-plr", "mix-plr"):
        session = uuid.uuid4().int % 999999 + 1
        plr_directory = Path(os.environ["USERPROFILE"]) / "AppData/LocalLow/Unity Technologies/UnityEnvironment/WalkerPLR" / str(session)
        plr_directory.mkdir(parents=True, exist_ok=False)
        parameters["plr_session"] = float(session)
    walker = config["behaviors"]["Walker"]
    if args.keep_checkpoints is not None:
        walker['keep_checkpoints'] = args.keep_checkpoints
    if args.from_step is not None:
        walker['init_path'] = f'Walker-{args.from_step}.pt'
        if Path(args.from_run).name != args.from_run or not (ROOT / 'results' / args.from_run / 'Walker' / walker['init_path']).is_file():
            parser.error('Requested stage checkpoint is missing')
    walker["trainer_type"] = "walker_finetune" if args.method == "finetune" else "walker_residual"
    if args.method != "finetune":
        walker["network_settings"].update(hidden_units=128, num_layers=2, normalize=True)
    walker["hyperparameters"].update(batch_size=512, buffer_size=5120)
    walker.update(max_steps=args.steps, summary_freq=5000, threaded=False,
                  checkpoint_interval=args.checkpoint_interval, even_checkpoints=False)
    output.mkdir(parents=True)
    # Include newly added, uncommitted implementation files omitted by git diff.
    snapshot = output / "source-snapshot"
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, text=True).splitlines()
    snapshot_hashes = {}
    for name in untracked:
        file = ROOT / name
        if file.is_file() and file.stat().st_size <= 5000000:
            destination = snapshot / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)
            snapshot_hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (output / "source-snapshot-sha256.json").write_text(json.dumps(snapshot_hashes, indent=2))
    config_path = output / "configuration.yaml"
    config_path.write_text(yaml.safe_dump(config))
    alpha = 0 if args.mode == "frozen" or args.method == "finetune" else args.alpha
    metadata = dict(vars(args), alpha=alpha, run_id=run_id, foundation=str(args.foundation.resolve()),
                    source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    protocol="walker-training-recipe-v2.1", plr_directory=str(plr_directory) if plr_directory else None, platform=platform.platform(),
                    python=sys.version,
                    local_diff=subprocess.check_output(["git", "diff"], cwd=ROOT, text=True),
                    foundation_sha256="36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128",
                    terrain_observations=TERRAIN_OBSERVATIONS,
                    dynamics_observations=DYNAMICS_OBSERVATIONS if args.dynamics_context else [])
    (output / "run.json").write_text(json.dumps(metadata, default=str, indent=2))
    command = [sys.executable, str(HERE / "learn.py"), str(config_path),
               f"--run-id={run_id}", f"--torch-device={args.device}", f"--seed={args.seed}",
               "--time-scale=10", "--timeout-wait=180"]
    if args.mode != "train":
        command += ["--inference", "--deterministic"]
    if args.from_run:
        if Path(args.from_run).name != args.from_run:
            parser.error("from-run must be a run ID")
        previous = json.loads((HERE / "runs" / args.from_run / "run.json").read_text())
        if previous["mode"] != "train" or previous["alpha"] != alpha or previous.get("method", "residual") != args.method:
            parser.error("from-run must identify a training run with the same method and alpha")
        if previous.get("dynamics_context", False) != args.dynamics_context:
            parser.error("from-run requires matching dynamics context (3D or 8D)")
        if not (ROOT / "results" / args.from_run / "Walker/checkpoint.pt").is_file():
            parser.error("training checkpoint is missing")
        command += [f"--initialize-from={args.from_run}"]
    if args.resume_from:
        if Path(args.resume_from).name != args.resume_from:
            parser.error("resume-from must be a run ID")
        previous = json.loads((HERE / "runs" / args.resume_from / "run.json").read_text())
        defaults = dict(force_scale=1.0, damper_scale=1.0, flat_probability=0,
                        dynamics_context=False, mass_scale=[1.0] * 4, terrain_pool=False)
        for key in ("terrain", "seed", "alpha", "flat_probability", "friction",
                    "force_scale", "damper_scale", "damper_range", "mass_scale",
                    "mass_range", "dynamics_context", "slope", "slope_range", "friction_range", "joint_pool", "terrain_pool"):
            if previous.get(key, defaults.get(key)) != metadata.get(key):
                parser.error(f"resume mismatch: {key}")
        if previous["mode"] != "train" or previous.get("method", "residual") != args.method:
            parser.error("resume requires a matching training method")
        import torch
        source_checkpoint = ROOT / "results" / args.resume_from / "Walker/checkpoint.pt"
        state = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        step = int(state["global_step"]["_GlobalSteps__global_step"].item())
        if step >= args.steps:
            parser.error("total steps must exceed saved step")
        metadata.update(resumed_step=step, schedule_note="Extend original linear schedules to new total budget; Unity and RNG restart at the same seed")
        (output / "run.json").write_text(json.dumps(metadata, default=str, indent=2))
        destination = ROOT / "results" / run_id / "Walker/checkpoint.pt"
        destination.parent.mkdir(parents=True)
        shutil.copy2(source_checkpoint, destination)
        command.append("--resume")
    unity_log = output / "unity.log"
    unity_command = [str(args.editor), "-batchmode", "-nographics", "-projectPath",
                     str(ROOT / "Project"), "-executeMethod", "LocalMacRepro.StartEvaluation",
                     "-logFile", str(unity_log)]
    if args.method != "finetune":
        unity_command.append("-walkerResidualContext")
    if args.dynamics_context:
        unity_command.append("-walkerDynamicsContext")
    if args.method == "blind":
        unity_command.append("-walkerBlindDynamics" if args.dynamics_context else "-walkerBlindContext")
    env = dict(os.environ, WALKER_FOUNDATION=str(args.foundation.resolve()),
               WALKER_RESIDUAL_ALPHA=str(alpha), PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(str(ROOT / name) for name in ("ml-agents", "ml-agents-envs")))
    env.pop("WALKER_PLR_DIR", None)
    if plr_directory is not None:
        env["WALKER_PLR_DIR"] = str(plr_directory)
    if args.device == 'cpu':
        env['WALKER_RECIPE_CPU'] = '1'
        env['CUDA_VISIBLE_DEVICES'] = ''
    else:
        env.pop('WALKER_RECIPE_CPU', None)
    (output / "commands.json").write_text(json.dumps(dict(trainer=command, unity=unity_command), indent=2))
    print("Output directory:", output, flush=True)
    if args.prepare_only:
        print("PREPARED ONLY: no Unity or trainer process started", flush=True)
        return
    rows = []
    source = None
    print(run_id, flush=True)
    with (output / "python.log").open("w") as log:
        trainer = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        editor = None
        try:
            editor = subprocess.Popen(unity_command, cwd=ROOT, stdout=log, stderr=log,
                                      env=os.environ.copy(),
                                      creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                if source is None and unity_log.exists():
                    match = re.search(r"Walker fixed-route CSV: (.+\.csv)", unity_log.read_text(errors="replace"))
                    if match:
                        source = Path(match.group(1).strip())
                if source and source.exists():
                    complete_lines = source.read_text().rpartition("\n")[0].splitlines()
                    rows = [row for row in csv.DictReader(complete_lines)
                            if row["outcome"] in {"success", "fall", "timeout"}]
                if args.mode != "train":
                    by_agent = defaultdict(list)
                    for row in rows:
                        by_agent[row["agent"]].append(row)
                    episodes_per_agent = args.episodes // 10
                    if len(by_agent) == 10 and all(
                        len(episodes) >= episodes_per_agent for episodes in by_agent.values()
                    ):
                        rows = [row for episodes in by_agent.values()
                                for row in episodes[:episodes_per_agent]]
                        break
                status = trainer.poll()
                if status is not None:
                    if status == 0 and args.mode == "train" and rows:
                        break
                    raise RuntimeError(f"Trainer exited with {status}; see {output}")
                if editor.poll() is not None:
                    raise RuntimeError(f"Unity exited with {editor.returncode}; see {output}")
                time.sleep(2)
            else:
                raise TimeoutError(f"Run timed out; see {output}")
        finally:
            stop(trainer, signal.SIGINT)
            if editor is not None:
                stop(editor, signal.SIGTERM)
    if plr_directory is not None:
        audit = plr_directory / "score-audit.csv"
        if not audit.exists() or not audit.stat().st_size:
            raise RuntimeError("PLR produced no scores; run is invalid")
        shutil.copytree(plr_directory, output / "plr-audit")
    parameters = config["environment_parameters"]
    conditions = [(parameters.get("slope_degrees", 0), parameters["ground_friction"],
                   parameters["ground_friction"])]
    if args.flat_probability:
        conditions.append((0, 0.6, 0.6))
    pool_levels = json.loads(pool_file.read_text())['levels'] if args.joint_pool else None
    for row in rows:
        if pool_levels is not None:
            level_id = int(row["joint_level_id"])
            if not 0 <= level_id < 64:
                raise RuntimeError("Missing joint terrain ID")
            columns = ("slope_degrees", "ground_static_friction", "damper_scale",
                       "left_arm_mass_scale", "right_arm_mass_scale", "left_leg_mass_scale", "right_leg_mass_scale")
            if any(abs(float(row[col])-expected) > 0.00011 for col,expected in zip(columns,pool_levels[level_id]["values"])):
                raise RuntimeError("Applied joint condition does not match assigned pool ID")
        for column, bounds in (("slope_degrees", args.slope_range),
                               ("ground_static_friction", args.friction_range),
                               ("ground_dynamic_friction", args.friction_range)):
            if bounds is not None and not bounds[0] - 0.0001 <= float(row[column]) <= bounds[1] + 0.0001:
                raise RuntimeError(f"Applied terrain outside configured bounds: {column}")
        expected_dynamics = dict(force_scale=args.force_scale,
                                 max_joint_force_limit=20000 * args.force_scale,
                                 joint_drive_damper=5000 * float(row["damper_scale"]), joint_spring=40000)
        for column, (lower, upper) in dynamics_conditions.items():
            if not lower - 1e-6 <= float(row[column]) <= upper + 1e-6:
                raise RuntimeError(f"Applied dynamics outside configured bounds: {column}={row[column]}")
        for column, expected in expected_dynamics.items():
            if not math.isclose(float(row[column]), expected, rel_tol=1e-6, abs_tol=0.001):
                raise RuntimeError(f"Applied dynamics mismatch: {column}")
        actual = tuple(float(row[column]) for column in
                       ("slope_degrees", "ground_static_friction", "ground_dynamic_friction"))
        if not any(all((args.slope_range is not None if i == 0 else args.friction_range is not None)
                       or abs(a - e) <= 0.0001 for i, (a, e) in enumerate(zip(actual, expected)))
                   for expected in conditions):
            raise RuntimeError(f"Applied terrain differs from configuration: {actual}")
    with (output / "episodes.csv").open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outcomes = {name: sum(row["outcome"] == name for row in rows)
                for name in ("success", "fall", "timeout")}
    summary = dict(run_id=run_id, episodes=len(rows), **outcomes,
                   success_rate=outcomes["success"] / len(rows),
                   mean_progress=sum(float(row["forward_distance"]) for row in rows) / len(rows))
    successful = [float(row["seconds"]) for row in rows if row["outcome"] == "success"]
    summary["mean_success_seconds"] = sum(successful) / len(successful) if successful else None
    condition_counts = defaultdict(int)
    for row in rows:
        condition_counts[f'{row["slope_degrees"]}deg/{row["ground_static_friction"]}friction'] += 1
    summary["terrain_episode_counts"] = dict(condition_counts) if len(condition_counts) <= 20 else {"distinct_conditions": len(condition_counts)}
    summary["applied_dynamics_ranges"] = {}
    for column in (*dynamics_conditions, "total_mass_kg"):
        values = [float(row[column]) for row in rows]
        summary["applied_dynamics_ranges"][column] = [min(values), max(values)]
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
