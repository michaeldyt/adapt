# Stage 1: terrain sampler comparison

There are three distinct operations: recompute the 300k-step table from recorded outcomes; audit original episodes if they are available separately; or train **new** policies in the historical Windows Unity Editor. Only the first two can reproduce the recorded outcomes. The Stage 2/3 Linux Players are not the Stage 1 simulator.

## Replay the locked outcomes (Linux, macOS or Windows)

From the repository root, using Python 3.8+ and its standard library:

```sh
python3 analysis/stage1/replay.py
# Optional: after installing the foundation and the two stock Unity files below:
python3 analysis/stage1/prepare_two_factor.py --check
```

`replay.py` needs no checkpoint, Editor, Git, Torch, network or scratch directory. Expect **12 policies, 216 cells, 21,600 episodes**: four samplers × three trained seeds (701–703) × 18 conditions × 100 episodes. It checks the hashes of the plan, models, cell ledger and training pool in [`analysis/stage1/two-factor/`](../analysis/stage1/two-factor/) and verifies the model/seed/condition links, cohort and denominators.

The six columns are reference, slope only, friction only, moderate joint, far joint, and all OOD (16 non-reference conditions). Within each seed, conditions receive equal weight. The table reports the mean and sample standard deviation across the three training seeds, not an episode-level confidence interval.

`prepare_two_factor.py --check` separately checks the reconstruction sources, stock assets and foundation. It requires the [two stock Unity files](#stock-unity-files) and the external checkpoint, either restored or inside `artifacts/walker-runtime.tar.gz`. It can run on Linux without launching Unity.

### Optional: original episodes and policies

The original `experiments/residual/runs/walker-formal-300k-v1/delivery.zip` was shared separately and is **not** in the runtime archive. The locked JSON counts are sufficient for the table, not for auditing every episode or loading the 12 original policies. If you have that original file:

```sh
python3 analysis/stage1/replay.py --delivery /path/to/delivery.zip
```

This reads `evaluation/<method>/<seed>/<case-id>/episodes.csv` inside the ZIP, checks the quota (10 unique episodes for each of 10 Walkers), applied physics and outcomes, and compares fresh counts with the ledger. It hashes `models/<method>/<seed>/Walker-<step>.pt` against `models.json`. It does not unpickle or execute model code. A new training run is not expected to match historical checkpoint identities.

## How the two-factor experiment works

All four methods start from the same frozen 243-D flat-ground foundation actor. The residual actor and separate critic see the body plus eight terrain/dynamics scalars. The executed action is the foundation action plus `0.2*tanh(z)`, clipped to [-1, 1]. Residual PPO uses two 128-unit layers, normalized inputs, batch/buffer 512/5120, three epochs, linear learning rate from 0.0003, clip 0.2, gamma 0.995 and lambda 0.95. Each seed/method trains for 300,000 environment steps; evaluations use the final numbered checkpoint, including small step overshoot, not a checkpoint selected on held-out results.

The fixed 64-level training pool spans 5–7° slope and 0.15–0.45 absolute ground friction; the other five dynamics factors stay fixed. Uniform draws levels uniformly. PLR, PLR-sharp and Weak-region cover all 64 levels first. PLR ranks episode-mean absolute extrinsic GAE, mixing 90% rank priority with 10% staleness (rank weights `1/r` or `r^-10` for sharp). Weak-region splits at 6° and 0.30 friction. It samples 50% uniformly and 50% uniformly within the weakest region by `(successes+1)/(n+2)` over its last 32 completed outcomes; ties are random. The ten Walkers share a sampler. Interrupted episodes do not update it. Evaluation uses fixed conditions, deterministic actions and the first 10 completed episodes per Walker. Falls and timeouts remain in the denominator.

## Stock Unity files

Stage 1 training uses two unmodified files from Unity ML-Agents. They are not redistributed here. To get the versions expected by the materializer, run this in PowerShell from the repository root:

```powershell
$Unity = 'https://raw.githubusercontent.com/Unity-Technologies/ml-agents/a2777719560e4676be99e2ea128c5eb1fbeb3dbb'
$Vendor = New-Item -ItemType Directory -Force 'artifacts/stage1'
Invoke-WebRequest "$Unity/com.unity.ml-agents/Plugins/ProtoBuffer/Grpc.Core.dll" -OutFile (Join-Path $Vendor.FullName 'Grpc.Core.dll')
Invoke-WebRequest "$Unity/Project/Assets/ML-Agents/Examples/Walker/WalkerRagdoll.fbx" -OutFile (Join-Path $Vendor.FullName 'WalkerRagdoll.fbx')
```

For an offline host, copy both files into `artifacts/stage1/`. The materializer verifies their contents before use. Table replay does not need either file.

## Reconstruct the training worktree offline

The materializer reads the [inventoried source tree](../historical/stage1/) and the vendored Python packages in this release. No development repository, credentials or fetch is needed.

- **Baseline:** Walker scene, prefab dependencies, materials, models, scripts and Unity meta IDs; project settings, locked package manifests, local ML-Agents runtime/editor scripts and Windows x64 gRPC plugins. `baseline.blobs` identifies baseline source files by content.
- **Training overlay:** the terrain pool, residual PPO sources and evaluation drivers used to recreate the two-factor protocol. The materializer checks the files against the bundled inventory before preparing the run directory.
- Foundation: `results/flat-foundation-v1/Walker/checkpoint.pt`, SHA-256 `36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128`. Optionally supply that file or the exact historical `flat-foundation-v1.zip` (whole ZIP SHA-256 `582f480ac132be1f54842e307319a05e230c3bc3e7f09a1a9a2b87fb921c56e4`) as the second positional argument. Do not substitute an ONNX export or a later checkpoint.

From Windows PowerShell in the release root (or use `python3 analysis/stage1/prepare_two_factor.py /new/outside/directory` on Linux to inspect the reconstructed files):

```powershell
$Adapt = (Get-Location).Path
$Run = Join-Path (Split-Path -Parent $Adapt) 'walker-stage1-two-factor'
python "$Adapt/analysis/stage1/prepare_two_factor.py" $Run
```

The destination must **not yet exist** and must be outside this checkout. Python 3.8+ and a local `git` executable suffice. The original runner records `git rev-parse HEAD`, diffs and untracked files. Preparation creates a new source-only Git revision inside `$Run`, without requiring a configured user identity. This revision identifies the reconstructed tree. The checkpoint and new outputs are outside its history.

### Configure Windows and launch

Fresh training requires **64-bit Windows**, licensed **Unity Editor 6000.0.77f1 (88f89d0d8b31)** with the packages in `$Run/Project/Packages/packages-lock.json` available, and **Python 3.10.12** with the ML-Agents dependencies. Unity and package-manager registries, Python wheels and installers are not redistributed. Provision these platform dependencies ahead of time on an offline training host; a fresh Editor cache otherwise needs Unity's package registry. Close other Editors on `$Run/Project` before launching. The PLR bridge uses the Windows `LocalLow` directory; the formal driver uses `msvcrt` file locking. A Linux Player or a different ML-Agents wheel is not a substitute.

In the same PowerShell session, for a connected **dependency installation** (training itself needs no remote Git source):

```powershell
conda create -n adapt-stage1 python=3.10.12 pip -y
conda activate adapt-stage1
Set-Location $Run
python -m pip install 'setuptools==80.9.0' wheel
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -e ./ml-agents-envs -e ./ml-agents
python -m pip check
```

For an offline install, use a pre-provisioned Python 3.10.12 environment and a Windows CPython 3.10 wheelhouse containing Torch 2.8.0 and **all** dependencies from both local `setup.py` files. With that environment active:

```powershell
Set-Location $Run
$Wheels = 'D:/wheelhouse'
python -m pip install --no-index --find-links $Wheels 'setuptools==80.9.0' wheel 'torch==2.8.0'
python -m pip install --no-index --find-links $Wheels --no-build-isolation -e ./ml-agents-envs -e ./ml-agents
python -m pip check
```

Use the launcher from `$Adapt`, but train with the Python packages installed from `$Run`:

```powershell
# Default editor: %ProgramFiles%/Unity/Hub/Editor/6000.0.77f1/Editor/Unity.exe
python "$Adapt/analysis/stage1/run_two_factor.py" $Run
# Only this switch starts 12 fresh CPU PPO trainings and 216 deterministic evaluations.
python "$Adapt/analysis/stage1/run_two_factor.py" $Run --execute
# For a nonstandard installation, insert the executable path after $Run:
# python "$Adapt/analysis/stage1/run_two_factor.py" $Run 'D:/Unity/Editor/Unity.exe' --execute
```

Preflight checks the prepared sources and checkpoint, runs `experiments/residual/check_local.py --dynamics-context --foundation <prepared checkpoint>`, compares the driver's design with the locked plan, and invokes its design preflight. No Unity Editor is opened until `--execute`. The launcher passes the prepared `--foundation` and selected `--editor` to the training and evaluation processes. New results are written under `$Run/experiments/residual/runs/walker-formal-300k-v1/`. Fresh training may differ numerically; a passing preflight does not establish a completed training batch.

## Separate 600k four-factor follow-up

The archived four-factor comparison varies slope, ground friction, and both leg masses. Its 64-condition training pool, 12 evaluation cases, model identities, all 180 per-condition outcome counts, and Unity episode logs are in [`analysis/stage1/four-factor-600k/`](../analysis/stage1/four-factor-600k/). The matched training-source snapshots are in [`historical/stage1/four-factor-600k/`](../historical/stage1/four-factor-600k/).

Run `python3 analysis/stage1/replay_four_factor.py` to verify the file hashes, training pool, training records, applied physics, and all 18,000 evaluation episodes, then recompute the summaries. `make tables` runs this check with the two-factor and Stage 2/3 table replays. The primary metric gives equal weight to the eight joint-shift conditions within each training seed, then reports mean and sample SD across the three seeds.

The original four-sampler models were evaluated on the locked 12-case panel. Weak-region-4D was trained and later evaluated on that same panel after those cases were already known. This is a same-panel follow-up rather than an independent held-out confirmation. It did not outperform Uniform on the primary joint-shift metric. Checkpoint files, the flat-ground foundation weights, and Unity binaries are not included. The model registry records checkpoint digests, and the README describes the external runtime requirements.
