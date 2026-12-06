# Stage 1 four-factor follow-up

This directory records the separate 600k-step Stage 1 comparison over slope, ground friction, and left/right leg mass. It extends the Stage 1 record with the original four-sampler cohort and the later Weak-region-4D cohort.

## Replay and validation

From the repository root, run:

```sh
python3 analysis/stage1/replay_four_factor.py
```

The replay checks `SHA256SUMS`, both locked plans, the shared 12-case panel, the 15 model identities, the training-pool digest, all 180 evaluation CSVs, the episode outcome counts, applied physics, and the 15 compressed training-episode logs. It then prints the three-seed results. `make tables` runs this check as part of the repository's normal table replay.

Each evaluation cell contains 100 episodes from ten Walkers, with ten episodes per Walker. The primary comparison averages the eight joint-shift conditions equally within each seed. The included per-episode logs make it possible to audit both the reported cell counts and the physics applied in Unity.

## Experimental cohorts

The original 600k cohort contains Uniform, PLR, PLR-sharp, and the original Weak-region sampler, trained with seeds 701–703. The supplemental cohort contains Weak-region-4D trained with those same seeds. Both cohorts use the same frozen flat-ground foundation, 64-condition pool, 12 evaluation cases, and 600k PPO-step budget. The 4D sampler divides the training pool by slope, friction, and left/right leg-mass thresholds, then mixes uniform draws with draws from the weakest occupied region.

All five methods use the shared frozen flat-ground foundation and a trainable residual actor and critic with residual scale 0.2. The supplemental Weak-region-4D models were evaluated on the already-used 12-case panel. This is a same-panel follow-up, not a separate held-out confirmation. On the eight joint-shift conditions, Weak-region-4D averaged 67.79% and Uniform averaged 69.58% across the three seeds. The results do not show a Weak-region-4D improvement over Uniform.

## Contents and limits

- `baseline/` and `weak-region-4d/` contain the two original plans, cell ledgers, model identities, training configurations, summaries, training-episode logs, per-condition evaluation episodes, and the exact recorded local-source patches. Training episode logs are stored as deterministic gzip files with a checksum for the uncompressed CSV.
- `four-factor-cells.csv` is a normalized 180-row table generated from the cell ledgers. The replay validates it against the ledgers and the raw episode logs.
- `WalkerBilateralBandV2.json` is the shared training pool. Its SHA-256 is recorded in both plans.
- `SHA256SUMS` covers this directory's data files. The replay also verifies the independent source-snapshot manifest under `historical/stage1/four-factor-600k/`.
- Model records retain the run name, selected checkpoint step, and checkpoint SHA-256. The checkpoint files and Unity binaries are not included. The flat-ground foundation checkpoint is also external to this release.
- The matching training source snapshots are under [`historical/stage1/four-factor-600k/`](../../../historical/stage1/four-factor-600k/). Their `SHA256SUMS` records the exact source files shipped with the training handoff.

The replay verifies recorded evaluation evidence. It does not recreate Unity runs or assert that fresh training will produce byte-identical checkpoints.
