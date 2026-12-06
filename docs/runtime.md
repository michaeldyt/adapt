# Runtime reference: Stages 2 and 3

Use the [runtime setup in the README](../README.md#runtime-setup) first. Commands below assume the same Linux shell with `PY`, `R`, `D`, `W`, and `CPU` set and a fresh output directory per command. Running a frozen scorer produces **new episodes**; rerunning a trainer produces **new weights**. Checksums and table replay verify existing data, not new runs.

## Which inputs does a run need?

[`assets.tsv`](../repro/runtime/assets.tsv) records the size, digest and destination of every file in the external runtime archive. The public repository contains the inventory, not the archive. To inspect the inventory or check an installation:

```bash
python3 "$D/provision.py" list
python3 "$D/provision.py" check
# A subset can be restored and checked independently, e.g. the shared foundation:
T=$(mktemp -d)
python3 "$D/provision.py" restore --archive artifacts/walker-runtime.tar.gz --groups foundation --root "$T"
python3 "$D/provision.py" check --groups foundation --root "$T"
```

The complete inventory is **1,548 files / 1,421,875,144 bytes**; `foundation` is one 4,812,873-byte checkpoint. Restore never replaces a conflicting file. Use the following groups if storage is limited; pass them to both `restore --groups ...` and `check --groups ...`. Experiment commands read the installed files at the repository root, not from the example `$T`.

| Task | Inventory groups |
|---|---|
| Refit the 64-D motion encoder from fixed rows | `motion` |
| Recollect and check both motion datasets | `motion foundation train-player velocity-player` |
| Train the 21 source policies (default encoder) | `foundation model protocol train-player eval-player` |
| Build a plan from archived sources, score first visit, run target PPO | `sources model protocol train-player eval-player` |
| Rescore archived target endpoints | Above plus `ledgers endpoints` |
| Dense retest with historical parity checks | `sources model protocol ledgers coarse endpoints train-player eval-player` |
| Frozen cue interventions | `sources protocol ledgers coarse eval-player` |
| Historical two-factor comparison | `film film-player`; add `foundation` to train |

The `initial` group preserves the seven migrated initializations and the earlier control provenance receipts. Source training can recreate matched-protocol initializations from the foundation instead. Historical configuration receipts are evidence, not runnable host-independent YAMLs.

There are four Linux x86-64 Players. Append `/Walker.x86_64` to each directory. Their launchers are **not** unique identifiers: the stored runtime digest covers the deployed game data/DLLs and native Player as well as the executable.

| Role | Directory in `builds/` | `unity_runtime_manifest_v2` SHA-256 |
|---|---|---|
| Production (source PPO, all seven-method evaluation) | `walker-body-context-v2` | `2f34184e56370026faf0bc4e7b56ef507f1b64ea49479b914b8b988a6a559f1f` |
| Position labels (motion capture, target rollouts) | `walker-body-joint-labels-v2` | `35474bdf6aa2414966d18aeb85aa79b3175767afcbb7ac012bfae7ca4cde5975` |
| Matched point velocities | `walker-body-joint-velocities-v1` | `0cb02bada327476b9fc30d4d2f5eb83ffdd2f4a5e10f3ee91bb4db9edf8ac3e0` |
| Historical slope/friction experiment only | `walker-integrated-context` | `16cdb27a8aa1cb5bf3dc8d5e1743ef9cd692e9c61cd3258c572ab173cc87051f` |

The two Stage 2/3 targets share the same train and evaluation Players. `damping-high` is +3°, friction scale 0.85, damping scale 1.85; `slope-high` is +9°, 0.85, 1.4. All four limb-mass scales are one. The production vector has 243 body/task coordinates plus seven physical values. Private marker readings never become extra PPO inputs. The shared flat foundation (243 inputs; original step 1,187,207) has SHA-256 `36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128`. The seven-factor study uses new source training from this foundation, **not** the winners of the Stage 1 sampler experiment. Running the shipped Players does not require a Unity Editor. Rebuilding those exact binary fingerprints from Unity source is not part of this workflow.

## Recollect or refit the representation

For a new fit on archived data (no Player launch), use the [Stage 2 refit command](../README.md#stage-2--motion-features-and-first-visit-transfer).

There are 102,400 training and 24,576 validation transitions from the 64 source levels, each with corresponding position/action and same-anchor velocity shards. These are not 253,952 independent observations. The fitter checks manifests and shard digests. It trains a 250→128 ELU→64 encoder and a decoder conditioned on the 39-D issued action, for 600 epochs with Adam, learning rate 0.001, batch 1,024, and model/order seeds 72031/72032. PPO consumes `velocity.pt`, **not** the fit decoder. The original encoder digest is `944e19631067356ddc36b10bad5bb0772d21ec428c14ff62d1e82e772c1bd7f5`.

To collect again instead, use **new** sibling directories. The original position collector also fits a position-only predictor; that artifact is not the 64-D encoder.

```bash
xvfb-run -a taskset -c "$CPU" "$PY" "$R/body_world_pretrain.py" \
  --env builds/walker-body-joint-labels-v2/Walker.x86_64 --output "$W/position-new" \
  --lanes 1 --base-port 26300 --device cuda:0
"$PY" "$D/matched_motion.py" position --fresh "$W/position-new" --out "$W/position-view"
xvfb-run -a taskset -c "$CPU" "$PY" "$R/body_velocity_capture.py" \
  --env builds/walker-body-joint-velocities-v1/Walker.x86_64 --reference "$W/position-view" \
  --output "$W/velocity-new" --lanes 1 --base-port 26400
"$PY" "$D/matched_motion.py" velocity --fresh "$W/velocity-new" --out "$W/velocity-view"
"$PY" "$R/body_latent_fit.py" --mode velocity --latent-width 64 --reference "$W/position-view" \
  --velocity-data "$W/velocity-view" --output "$W/fit-recollected" --device cuda:0
```

The matcher checks all 128 fresh shard receipts, layout, ordering, runtime and bytes for each dataset before making a view with the original manifests and links to the **new** shards. Elapsed time, source-file hashes and host paths in the new metadata need not match. The original and new collections remain intact. If shard parity fails, the new collection does not reproduce the locked fitting input: do not substitute old shards behind a new receipt.

## Source training and target runs

The README gives the [source-training path](../README.md#stage-2--motion-features-and-first-visit-transfer) and the [target runner and fresh-cohort table exporter](../README.md#stage-3--target-adaptation).

Omit `--encoder` to train from the published fit. Omit `--trained` to use the **21 published source checkpoints** from the [source registry](final_body_grid_sources.csv). Configuration and optimizer checks accompany fresh training; the six control initializations predate the integrated body-policy implementation. A new matched-protocol run need not yield byte-identical controls. All seven architectures use the same uniform source sampling and approximately one million source transitions per seed. No target labels enter the fit or source initialization.

`study.py run` performs the 42 first visits, then 42 same-source adaptation runs with new target optimizers. Each frozen node scores the first five completed episodes of each of ten Walkers. Source actor, critic and state normalization come from the matching source seed; the representation stays frozen. The published 16-node curves end at nominal 262144, actual **262150** transitions (3,381 PPO minibatch updates). See `<study>/{zero,adapt}/<arm>-s<seed>-<target>/attempt-0001/`. A shared position-only `decoder.pt` is fingerprinted by the common runner; it is not the 64-D representation's decoder and these seven arms do not update it.

To **score** rather than resume an archived target endpoint:

```bash
xvfb-run -a taskset -c "$CPU" "$PY" "$D/study.py" endpoint --method learned --seed 2 \
  --target slope-high --out "$W/learned-s2-uphill-end" --port 28400
```

The script joins the same method/seed across source and endpoint records and checks the final actor SHA against its curve. Endpoints contain the actor only. A source checkpoint, a frozen endpoint actor and an initialization are not interchangeable. The release drivers relocate paths in the external receipts; never execute an archived host's training YAML or command log. The full external input is `artifacts/walker-runtime.tar.gz`.

## Dense retest and frozen cue substitution

```bash
# Optional input-only acceptance; use a different name for the full run.
"$PY" "$D/dense.py" --study "$W/dense-inputs" --plan-only
"$PY" "$D/dense.py" --study "$W/dense" --cpus "$CPU" --port 30210
"$PY" "$R/uphill_dense_analysis.py" --study "$W/dense" --output "$W/dense-analysis"
"$PY" "$R/uphill_context_probe.py" run --study "$W/cues" --cpus "$CPU" --port 29800
```

The dense driver uses 2 methods × 3 source seeds × 2 targets × 2 target-training streams (`26000+seed` replay, `101000+seed` new). It scores two 100-episode panels (`88100+seed`, `93100+seed`) per checkpoint, every 2,048 nominal transitions through 131,072 and then on the original sparse grid. The replay must match the first rollout and all 180 positive-budget coarse actor comparisons (file hash or exact tensor equality). The postprocessor checks its recomputed T70 and confirmation against the archived threshold rows. Outputs include `uphill_dense_{curves,hits,thresholds}.csv`. Two target streams reuse the same three source seeds.

The cue intervention keeps each physical environment and checkpoint fixed. It replaces only the reported damping or slope in the encoder, the direct policy path, or both, comparing with unchanged input. The original budgets are 0, 32768, 81920 (actual 0, 32770, 81920); `46000+seed` rechecks the original control counts and `96100+seed` supplies a second panel. The final `uphill_cue_counts.csv` contains 144 cells / 7,200 episodes. A cue intervention is not a new target-training trajectory.

## Historical two-factor Encoder–FiLM comparison

[`historical/film/`](../historical/film/) contains the nine source/configuration files for this comparison. The wrapper checks their roster and SHA-256 before importing them; it does not need the development repository. These policies use 249 inputs and a dedicated Player. Do not mix their weights with the seven-factor FiLM control.

```bash
python3 "$D/historical_film.py" --check-snapshot
# Previously selected 1.2M and 2M models: 12 models × 14 cells × 50 episodes.
xvfb-run -a taskset -c "$CPU" "$PY" "$D/historical_film.py" --full-only --out "$W/film-full"
# Or remeasure the 60 selected budget checkpoints on nominal/ID, reselect, then score full grids:
xvfb-run -a taskset -c "$CPU" "$PY" "$D/historical_film.py" --out "$W/film-selection"
# Or train both cohorts from the common foundation; reserve one visible GPU and free Unity ports:
CUDA_VISIBLE_DEVICES=0 xvfb-run -a taskset -c "$CPU" "$PY" "$D/historical_film.py" \
  --train --out "$W/film-retrained" --port 17300
```

The default uses the 60 archived checkpoints (10 budgets × 2 methods × 3 seeds), tests 9 nominal/ID cells × 50 episodes each, then runs the original plateau rule **before** OOD evaluation. Full grids use stochastic CPU scoring, evaluation seed `1000+seed`, and the first 50 completed episodes per cell, not a per-Walker quota. In `--train`, the released two-factor driver expects an existing Encoder cohort, so the wrapper first trains those three 2M Encoder runs from fresh migrations, then uses the released driver for three 2M FiLM runs, validation, selection and full grids. New configs and outputs are isolated under `--out`. Host scheduling is serial on one visible GPU, not the original three concurrent fixed GPU/CPU slots. Allocate the requested training base port and its +10/+20 offsets, and the historical evaluation ports 16000/16100/16200. The original linear 2M schedule is retained: a 1.2M checkpoint is not a separately trained 1.2M run.

The pretraining receipt and the bundled replay driver identify different versions of `experiment.py`. The external checkpoints and Player can be checked by digest, but the training launchers are not byte-identical.
