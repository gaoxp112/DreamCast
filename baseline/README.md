# iFLYTEK-PV 预测基线

## 三模型全量评测

使用本地权重做零样本推理。TimesFM-3.0 和 Chronos-2 分别跑 A（历史功率、历史天气和次日天气）、B（历史功率和历史天气）及仅历史功率三种输入。Chronos-Bolt Small 跑仅历史功率。三模型的同输入比较使用 `target_only` 一列。

每天用前一日 96 点预测当日 96 点，按目标时间戳归入官方划分，边界日可以使用上一划分中已观测的历史。训练集首日没有历史可用，评分覆盖 23,961 / 24,057 个训练点、全部 3,437 个验证点和全部 6,874 个测试点。以各模型的中位数预测在原始功率尺度上计算 MAE、MSE 和 RMSE。Chronos-Bolt Small 的原生预测长度为 64 点，官方推理接口用模型预测递推剩余 32 点。

从仓库根目录提交作业：

```bash
mkdir -p outputs/chronos2_logs
sbatch baseline/evaluate_pv.slurm timesfm-3.0
sbatch baseline/evaluate_pv.slurm chronos-2
sbatch baseline/evaluate_pv.slurm chronos-bolt-small
```

TimesFM 使用本机 Google 官方源码检出的 `src`（本次提交 `918df02c9d366b2145bc5876135fa2131d3ed2a6`），可通过 `TIMESFM3_SRC` 指向其他位置。模型权重位于 `/data2/USTCAGI2/models/`。每个 `outputs/pv_<模型>_<作业号>/` 内保存 `predictions.csv`、`metrics.csv` 和 `run.json`。

## 原始 Chronos-2 测试集运行

使用本地预训练权重做零样本推理，预测 iFLYTEK-PV 的 `real_power`。默认权重目录为 `/data2/USTCAGI2/models/chronos-2`，本机 `tslib` 环境已安装 `chronos-forecasting==2.2.1`。评测读取仓库根目录的 `config.yaml` 以对齐数据版本、历史长度、预测长度和天气列，并在代码中显式选择官方测试段。

从 DreamCast 根目录提交 CPU 作业：

```bash
mkdir -p outputs/chronos2_logs
sbatch baseline/chronos2.slurm
```

Slurm 日志在 `outputs/chronos2_logs/`，每次提交的结果保存在 `outputs/chronos2_test_<作业号>/`。也可以在已分配的计算节点上直接运行：

```bash
/data/USTCAGI2/.conda/envs/tslib/bin/python baseline/evaluate_chronos2.py \
  --model /data2/USTCAGI2/models/chronos-2 --device cpu --output outputs/chronos2_test
```

## 评测口径

- 测试段为 2024-10-13 09:30 至 2024-12-23 23:45 UTC（含两端），共 6,874 点。以每天 00:00 为预测起点，使用前一天 96 点历史预测当天 96 点，步长 15 分钟。测试首日可以使用验证段末尾已观测的历史。只计入测试段内的 58 点，之后 71 天各计入 96 点。
- 两组都输入前一天的实发功率和四列历史天气。A 组另输入当天四列已发布的融合天气序列；B 组只用历史值。数据包没有逐值天气预报发布时间，A 组按 DreamCast 的未来天气可见协议评测。各预测日独立推理，关闭跨窗口学习。
- 取 Chronos-2 的 0.5 分位数作点预测，保留原始功率尺度与负值。对全部测试时间点等权计算 MAE、MSE、RMSE。
- `predictions.csv` 包含目标时间、实测功率、最后一个历史观测时间以及 A/B 两组预测。`metrics.json` 记录聚合指标、模型和数据版本信息、输入字段及评测范围。仓库现有 DreamCast 窗口清单覆盖验证段的 20 天；比较模型时应让两方使用相同的测试时间点和输入条件。
