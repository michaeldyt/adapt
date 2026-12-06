# Stage 1 four-factor source snapshots

This directory preserves the relevant training and simulator code shipped with the two 600k four-factor result handoffs. `baseline/code/` contains the original four-sampler run and evaluation scripts. `weak-region-4d/` contains the later sampler implementation and its Walker C# changes. The exact source-file hashes are listed in `SHA256SUMS`.

The shared terrain and dynamics pool is stored with the results at [`analysis/stage1/four-factor-600k/WalkerBilateralBandV2.json`](../../../../analysis/stage1/four-factor-600k/WalkerBilateralBandV2.json). Stage 1's historical base project and unmodified ML-Agents dependencies are in [`historical/stage1/source/`](../source/).

Each source snapshot is evidence of the code associated with its recorded run. It is not a self-contained Unity project. Training requires the matching historical Walker project, Unity Editor, Python/ML-Agents environment, and external flat-ground foundation checkpoint. The repository does not include trained checkpoint weights or Unity binaries.
