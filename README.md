# ADAPT-Walker: Action-conditioned Dynamics-Aware Policy Transfer

*Learning how the body moves before learning how to adapt.*

[Introduction](#introduction) · [Quick start](#quick-start) · [Repository layout](#repository-layout) · [Terrain sampling](#stage-1--terrain-sampling) · [Motion features](#stage-2--motion-features-and-first-visit-transfer) · [Target adaptation](#stage-3--target-adaptation)

![ADAPT-Walker architecture: the encoder and action-conditioned decoder learn to predict body motion; the frozen encoder then supplies features to the PPO actor and critic.](docs/images/architecture.png)

## Introduction

ADAPT-Walker is a reinforcement learning project for testing how a simulated walker handles unfamiliar terrain and changes in its own body. The task is to reach a fixed goal before time runs out. Finishing the route on a familiar hill does not guarantee that the same policy can finish when the ground is steeper, the feet have less grip, or the joints resist movement more strongly.

The project tests two ways to prepare for those changes. The first changes **where the walker practices**: it gives more training time to terrain regions where the walker often falls. The second changes **what it learns from each step**: an encoder and decoder learn to predict how the body moves after an action. PPO then uses the frozen encoder to control the walker; it does not use the decoder to plan future steps. These are separate experiments. Stage 3 starts from the Stage 2 policies, not from the best Stage 1 sampler.

The public repository includes training code and recorded evaluation counts. You can reproduce the tables without Unity or a GPU. Running the simulator or retraining the policies also requires the external assets listed under [runtime setup](#runtime-setup).

## Quick start

Clone the `main` branch and open the repository root. With Python 3.10 or 3.11, GNU Make and `sha256sum`, run:

```bash
make tables
```

This needs no Unity, GPU, weights, network access or third-party Python packages. It prints the two-factor Stage 1 sampler comparison, validates the separate four-factor follow-up against its recorded Unity episodes, and writes ten Stage 2/3 CSVs to `results/tables/`. The command replays archived results and does not collect new episodes. To plot how route completion changes during adaptation:

```bash
python3 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r requirements/plot.txt
make figure PYTHON=.venv-plot/bin/python
# results/figure/stage3_adaptation_curves.pdf
```

For a first look at the outputs, open `stage2_zero_shot.csv` to see how often each source policy finished on arrival, then `stage3_seeds.csv` to see how much target practice each seed needed. Both are under `results/tables/`.

## Repository layout

```text
adapt/
├── analysis/
│   ├── stage1/           # Terrain sampler replay and Windows project reconstruction
│   └── stage2_3/         # First-visit scores, adaptation statistics and plotting
├── repro/
│   ├── context/          # PyTorch policies, motion encoder, PPO and Unity rollout code
│   ├── runtime/          # Asset installer, training launchers and evaluation commands
│   └── stage3-posvel64/  # Manifest for the 64-dimensional motion policy
├── config/ppo/           # Walker PPO configuration template
├── historical/           # Pinned sources for Stage 1 and the earlier FiLM comparison
├── requirements/         # Separate dependencies for plotting and training
├── third_party/          # Local ML-Agents trainer and Unity environment interface
├── docs/                 # Runtime guides and evaluation ledgers
└── Makefile              # `make tables`, `make figure`, `make verify-inputs`
```

`builds/` and `results/` appear after setup. The former holds executable Unity Players; the latter holds restored checkpoints and data as well as newly generated outputs. Use a separate output directory for each new run.

## Runtime setup

Skip this section for table or figure replay. **Unity Players, transition shards and training checkpoints are not distributed in this repository.** If you already have the matching runtime archive, place it at `artifacts/walker-runtime.tar.gz` and run:

```bash
# Verify the transport bytes before loading any model, then restore the allowlisted assets.
printf '%s  %s\n' f7f243de7a46111c5163ba134e26fb8c2b7ad298f83fa0257b5f76aa965e7204 artifacts/walker-runtime.tar.gz | sha256sum -c -
python3 repro/runtime/provision.py restore --archive artifacts/walker-runtime.tar.gz
```

The installer verifies each file's SHA-256. It restores the Players under `builds/` and the datasets, models and historical receipts under `results/`. Keep those inputs intact and use new output directories for your own runs. Only load checkpoints from a trusted source.

**Stages 2 and 3:** use Linux x86-64, Python **3.10.12**, Xvfb, `xauth`, `taskset`, and the native libraries needed by a Unity Linux Player. Frozen scoring runs on CPU; use a compatible NVIDIA GPU and driver for the encoder fit and source PPO training. The handoff does not bundle a driver, Python wheels, or a Unity Editor license. Prepare the following variables in the same shell as the later commands:

```bash
python3.10 -m venv .venv-walker
export PY="$PWD/.venv-walker/bin/python"
C="$PWD/requirements/walker-linux-py310.constraints.txt"
"$PY" -m pip install -c "$C" setuptools wheel
"$PY" -m pip install -c "$C" torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -c "$C" --no-build-isolation \
  -e ./third_party/ml-agents/ml-agents-envs -e ./third_party/ml-agents/ml-agents
"$PY" -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export R="$PWD/repro/context" D="$PWD/repro/runtime"
export W="$(mktemp -d "$PWD/results/adapt-run-XXXXXXXX")"
export CPU="$("$PY" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:4])))')"
```

## Stage 1 — Terrain sampling

Four samplers train the same residual PPO policy with the same frozen foundation and training budget. Weak-region sampling gives extra practice to slope/friction regions with low recent completion rates. It does **not** supply the starting checkpoint for Stage 2.

**Replay the comparison.** `python3 analysis/stage1/replay.py` checks the pool, policy identities and condition counts, then scores 12 policies across 216 cells (21,600 episodes). The unit of replication is the training seed, not the individual episode.

**Train the two-factor study again.** This requires Windows, Git, a licensed Unity **6000.0.77f1** Editor, Python **3.10.12**, the external flat-ground foundation checkpoint and [two stock Unity files](docs/stage1.md#stock-unity-files). Prepare those inputs before running the commands below in PowerShell. Do not substitute the modern Linux training configuration.

```powershell
$Adapt = (Get-Location).Path
$Run = Join-Path (Split-Path -Parent $Adapt) 'adapt-stage1-run'
$Editor = 'C:/Program Files/Unity/Hub/Editor/6000.0.77f1/Editor/Unity.exe'
python "$Adapt/analysis/stage1/prepare_two_factor.py" $Run
Set-Location $Run
py -3.10 -m venv "$Adapt/.venv-stage1"
$Py = "$Adapt/.venv-stage1/Scripts/python.exe"
& $Py -m pip install 'setuptools==80.9.0' wheel
& $Py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $Py -m pip install --no-build-isolation -e ./ml-agents-envs -e ./ml-agents
& $Py -m pip check
& $Py "$Adapt/analysis/stage1/run_two_factor.py" $Run $Editor
# Start the full 12-training / 216-evaluation batch only after the preflight succeeds:
& $Py "$Adapt/analysis/stage1/run_two_factor.py" $Run $Editor --execute
```

**Limit:** the original two-factor 300k trained policies and per-episode `delivery.zip` are not available. New training cannot recover those exact files. The separate four-factor 600k follow-up does include locked conditions and Unity episode records, although its checkpoint weights and Unity binaries are not distributed. Weak-region-4D reused the four-factor panel after those cases were known. See [Stage 1 protocols and provenance](docs/stage1.md).

## Stage 2 — Motion features and first-visit transfer

Stage 2 uses uniform source sampling, not the winning Stage 1 sampler. The motion encoder learns from 102,400 source transitions: body state and physics enter the encoder, while the decoder also receives the action and predicts the displacement and next velocity of 16 body anchors. Stage 2 compares the resulting policy with Encoder and FiLM **before** the first target update.

**Evaluate one archived source policy in Unity.** After [runtime setup](#runtime-setup), create a plan from the matched source weights. The following run is seed 0, high damping, 50 episodes:

```bash
"$PY" "$D/study.py" targets --study "$W/paired"
xvfb-run -a taskset -c "$CPU" "$PY" "$R/adapt_study.py" worker \
  --study "$W/paired" --stage zero --arm world-latent-posvel64-raw \
  --seed 0 --direction damping-high --out "$W/first-visit" --port 28400
cat "$W/first-visit/zero.json"
```

The archived comparator is **17 successes, 33 falls, no timeouts**. To evaluate the complete first-visit table without target training, run the same worker for arms `learned`, `film`, `world-latent-posvel64-raw`; seeds `0`, `1`, `2`; and directions `damping-high`, `slope-high`, with a separate `--out` directory for each combination. The full Stage 3 runner below also collects this panel.

**Refit the encoder and retrain the source policies** instead of loading their archived weights:

```bash
"$PY" "$R/body_latent_fit.py" --mode velocity --latent-width 64 \
  --reference "$PWD/results/body-world-joints-v2" \
  --velocity-data "$PWD/results/body-velocity-labels-v1" --output "$W/fit-64" --device cuda:0
CUDA_VISIBLE_DEVICES=0 "$PY" "$D/study.py" source --study "$W/source" \
  --encoder "$W/fit-64/velocity.pt" --cpus "$CPU" --port 27400
"$PY" "$D/study.py" targets --trained "$W/source" --study "$W/new-transfer"
```

This runs seven policy variants and three source seeds; the three first-visit methods are a subset. To recollect the simulator transitions rather than using the archived shards, follow the [runtime guide](docs/runtime.md). A new fit is a matched-protocol experiment, not a guarantee of byte-identical historical weights.

## Stage 3 — Target adaptation

Start from the matching **source** actor and critic for each policy and seed, not a target endpoint. The two targets change one property at a time: higher damping or a steeper uphill slope. PPO updates the actor and critic; the motion encoder stays frozen. Each of the 42 runs receives the same target budget.

```bash
# Use the paired plan created in Stage 2, or create it now if you skipped the example.
test -d "$W/paired" || "$PY" "$D/study.py" targets --study "$W/paired"
xvfb-run -a taskset -c "$CPU" "$PY" "$D/study.py" run --study "$W/paired" --port 28500
python3 analysis/stage2_3/regenerate.py --study "$W/paired" --tables-only --output "$W/new-tables"
# To use your newly trained Stage 2 policies instead, use --study "$W/new-transfer".
```

Each completed trajectory writes `curve.json` and `updates.json` under the plan's `adapt/` directory. `--study` reads the completed attempts and writes four tables for **your** cohort without mixing in historical results. **T70** is the actual transition count at the first of two consecutive evaluations with at least 70% route completion, calculated per seed before taking the median. A missing crossing is censored, not zero. The [runtime guide](docs/runtime.md) also covers endpoint-only evaluation, the dense T70 retest, input substitution and the historical two-factor FiLM comparison.

## License and acknowledgments

ADAPT-Walker source code is licensed under the [Apache License 2.0](LICENSE). Bundled third-party components retain their own [copyright and license notices](Third%20Party%20Notices.md). This license does not grant rights to separately supplied Unity Players or model weights.

ADAPT-Walker was made with Unity®. Unity is a trademark or registered trademark of Unity Technologies. Copyright © 2005–2026 Unity Technologies. All rights reserved.

AI assistance was used to prepare reproducibility scripts, documentation and release packaging. See the [release notes](docs/release.md) for the checks and limitations of this distribution.
