# Release scope and evidence

This repository contains the ADAPT-Walker training and evaluation software, configuration, and input ledgers. It does not contain Unity Players, training checkpoints or simulator transition shards. There is no runtime download attached to this source release.

The Git bundle contains one root commit on `main`. For an offline checkout, run `git clone -b main adapt-public.bundle adapt`.

## What the release contains

- **Architecture overview:** the [original method diagram](images/architecture.png) shows which layers are trained during motion pretraining and which stay frozen during PPO. It is bundled locally so the README works offline.
- **Stage 1:** the recorded terrain pool, evaluation plan, policy identities and per-condition counts. To assemble the training project, add the external foundation checkpoint and [two stock Unity files](stage1.md#stock-unity-files). Their original bytes are used locally but are not redistributed here.
- **Stages 2 and 3:** training and evaluation code, a source policy registry and evaluation counts. `analysis/stage2_3/film-cells/` holds the per-condition exports for the separate Encoder/FiLM comparison. See the [runtime protocols](runtime.md).
- **External inputs:** the [asset manifest](../repro/runtime/assets.tsv) lists the digest, size and destination of each required file. The expected full archive is 987,858,048 bytes, SHA-256 `f7f243de7a46111c5163ba134e26fb8c2b7ad298f83fa0257b5f76aa965e7204`. A fresh clone alone is sufficient to replay the tables, not to run the simulator.

## Verification

On this source distribution, `make tables` replayed 21,600 Stage 1 episodes from their recorded counts and wrote ten Stage 2/3 CSVs. `python3 repro/runtime/provision.py list` read all 1,548 inventory entries without installing any assets. `python3 repro/runtime/historical_film.py --check-snapshot` verified nine bundled source files.

With the external foundation checkpoint and both stock Unity files available locally, `python3 analysis/stage1/prepare_two_factor.py DESTINATION CHECKPOINT --vendor-assets DIRECTORY` verified the baseline, two drivers and 35 overlays, and created the Stage 1 training project. No Editor was launched and no policies were retrained. The root `LICENSE` was compared byte-for-byte with the Apache Software Foundation's version 2.0 license text.

The entries below describe checks on the earlier, asset-equipped distribution. They are not claims that a public clone contains those assets or that training was repeated for this release.

| Check | Observed result |
|---|---|
| `make tables` and `make figure` | All 15 input digests passed. Stage 1 covered 216 cells; all ten generated CSVs matched the previous verified results byte for byte, and the Stage 3 PDF was regenerated. |
| `analysis/stage1/prepare_two_factor.py` with a new destination | Reconstructed the historical project from local inputs, verified the baseline blobs, two drivers, 35 shipped overlays and foundation checkpoint. No Windows Editor was launched. |
| `provision.py restore` and `historical_film.py --check-snapshot` | Restored all 1,548 assets and verified the nine historical FiLM source/configuration files. The original seven-method plan resolved 21 distinct source policies across two targets; dense retest input planning also passed. |
| Stage 3 `regenerate.py --study` | Read the retained 42 completed attempt ledgers through the same reader used for a new cohort; its four tables matched the archived-count replay exactly. No synthetic trajectories were used. |
| Real Unity, seed 0, high damping | The frozen motion policy completed 17 of 50 routes, with 33 falls and no timeouts. A separate target PPO smoke collected 2,050 real transitions, matched the archived first-rollout digest, ran 27 minibatch updates and left the encoder unchanged. |

Linux playback used the supplied Players, the bundled ML-Agents Python modules, and an existing Python 3.10.12/PyTorch 2.8 environment. These checks do not establish a clean OS installation, completion of all training budgets, a Windows Editor build or bitwise equivalence across machines.

## Interpretation and limits

The main tables are reproducible from archived evaluation counts. The standard deviation is across independently trained source seeds; hundreds of repeated evaluation episodes are not hundreds of training replicates. Threshold comparisons use actual interactions, consecutive confirmed evaluations and censoring. The full source-PPO budget, one-time cost of motion pretraining and cost of target adaptation are distinct.

The four-factor Stage 1 study cannot be replayed from this release: the eight primary conditions, original 600k run exports and four-dimensional sampler implementation were not recovered. The two-factor counts suffice for its main table, but not an episode-by-episode audit. Evaluating Stage 2/3 policies in Unity requires external Players and weights. Fresh training need not reproduce historical weights byte for byte.
