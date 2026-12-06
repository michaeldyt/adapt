# 四因素 Weak-Region 复现

需要已配好 Unity、ML-Agents 和基础 Walker 策略的 recipe-v21 项目。三个实现文件基于本次正式运行的 recipe-v21 版本。把两个 C# 文件放在该项目的 `Project/Assets/ML-Agents/Examples/Walker/Scripts/`，把 `run.py` 放在 `experiments/residual/`。训练池为 `Project/Assets/ML-Agents/Examples/Walker/Resources/WalkerBilateralBandV2.json`。已有改动的工程请先比较差异。

## 训练

从 recipe-v21 根目录运行下列命令。将种子依次设为 701、702、703。独立短测使用种子 700 和 15000 步。

```powershell
python experiments/residual/run.py train WalkerFrictionStandard --bilateral-band --dynamics-context --method residual --seed 701 --alpha 0.2 --steps 600000 --sampler weak-region-4d --checkpoint-interval 300000 --keep-checkpoints 4
```

Unity 日志中的 `WeakRegion4D level map` 依训练池的 level ID 输出 64 个分区编号。最高到最低位依次代表坡度 ≥6°、摩擦 ≥0.30、左腿 ≥1.0 倍、右腿 ≥1.0 倍。每个分区保留最近 32 次成败记录。只在训练池实际覆盖的分区中选择最低成功率区，区内均匀抽取关卡。单独设置的全局均匀采样概率为 0.5。

## 复核模型

压缩包内的 `results/` 对应 recipe-v21 根目录下的同名目录，`runs/` 对应 `experiments/residual/runs/`。默认平地模型位置由 run.py 的 CHECKPOINT 指定，也可传入 `--foundation` 指向交付包内的 `foundation/checkpoint.pt`。从 `models.json` 取每个种子的 source 和 step，按 `plan.json` 的 case.values 指定环境。例如在 PowerShell 中从 recipe-v21 根目录运行下列命令，其中 `$packageDir` 为解压目录。

```powershell
$model = (Get-Content -Raw "$packageDir/models.json" | ConvertFrom-Json).'weak-region-4d/701'
$case = (Get-Content -Raw "$packageDir/plan.json" | ConvertFrom-Json).cases[4]
$v = $case.values
python experiments/residual/run.py evaluate WalkerFrictionStandard --seed 701 --dynamics-context --method residual --episodes 100 --alpha 0.2 --from-run $model.source --from-step $model.step --foundation "$packageDir/foundation/checkpoint.pt" --slope $v[0] --friction $v[1] --damper-scale $v[2] --mass-scale $v[3] $v[4] $v[5] $v[6]
```

以三个种子、12 个条件逐项评测。主指标是八个 joint 条件等权的成功率。对照模型与上一轮四因素交付包共享，补充包中的 previous 目录提供对照模型索引、逐条件结果与测试计划。两个包共同构成此次完整比较。
