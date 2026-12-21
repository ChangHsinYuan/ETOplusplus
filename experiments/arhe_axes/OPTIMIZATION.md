# 精度与效率优化实验

这轮只使用已有的 128 对训练图，以及与训练场景分离的 240 对开发图。MegaDepth-1500 和原始冻结标签继续保留，用于独立评估。已有发布版 ETO outdoor 和 mix31 局部单应性头用于所有方案，训练只更新小型路由器。

## 降低计算量

直接 ETO、一次局部更新、旧路由预算 4、旧路由预算 8 在同一张 RTX 3090 上交错运行。每对图像对应同一输入、ETO 权重、查询网格和 Fine。一次局部更新跳过路由特征和预算分配。Fine 的 16 个坐标位置使用一次广播索引写入，GPU 等值检查与原来的 16 次逐位置写入逐元素相同。计时涵盖匹配前向与实际分支，不包括数据准备和位姿评分。

## 更新训练目标

对训练集的每个根块先执行同样的五种候选动作，固定发布版 ETO 和单应性头。新训两个结构、训练样本、初值、优化器与步数相同的路由器。两者分别用 Fine 之前和 Fine 之后的像素误差差值作为监督。训练以一次根更新为参照，拟合额外动作减少了多少截断像素误差。路由特征只含置信度、相关性统计和首次更新的相对单应性。推理期间无真实标签输入。开发评价对两种监督均检查预算 4 和 8。报告的路由监督对照分两个互斥的 120 对区间，在两张 RTX 3090 上并行；每对内交错测同组方法。固定效率对照的 240 对均在同一张卡上完成。

```bash
CUDA_VISIBLE_DEVICES=3 python -u fine_gain.py ../arhe_unroll18 efficiency --out optimization
CUDA_VISIBLE_DEVICES=5 python -u fine_gain.py ../arhe_unroll18 collect --out optimization_matched
python -u fine_gain.py ../arhe_unroll18 fit --out optimization_matched
CUDA_VISIBLE_DEVICES=5 python -u fine_gain.py ../arhe_unroll18 evaluate --limit 240 --out optimization_matched
python optimization_summary.py optimization/efficiency_dev.csv
python optimization_summary.py optimization_matched/fine_dev.csv
CUDA_VISIBLE_DEVICES=1 python -u fine_gain.py ../arhe_unroll18 confirm --out optimization_matched
python optimization_summary.py optimization_matched/confirmation.csv
```


## 开发集结果

旧权重的同卡测试如下。时延统计跳过前 10 对。

| 方案 | AUC@20 | P50 / P90 ms | 实际窗口/根块 |
|---|---:|---:|---:|
| 直接 ETO | 81.67 | 34.77 / 37.76 | 0 |
| 只更新一次 | 81.18 | 40.81 / 216.42 | 1.00 |
| 旧路由预算 4 | 81.45 | 56.46 / 72.93 | 3.98 |
| 旧路由预算 8 | 81.31 | 69.23 / 121.29 | 7.98 |

从旧 8 窗切到旧 4 窗，中位延迟下降 18.4%，AUC@20 差 +0.14 点，95% 配对区间 [−1.25, +1.50]。一次更新的尾延迟受提交顺序影响。取前 64 对，在同卡每次计时前间隔 350 ms，间隔不计入延迟。对照中一次更新 P90 从 351.15 ms 变为 62.38 ms，旧 8 窗从 240.84 ms 变为 100.01 ms，四种方案的逐对位姿误差完全相同。这组测试用于辨别计时敏感性。

以下训练目标对比包含两个互斥的 120 对区间。每个区间用一张 3090 交错运行所有方法，表中 P50 为合并结果。

| 路由训练 | 4 窗 AUC@20 / P50 | 8 窗 AUC@20 / P50 |
|---|---:|---:|
| 旧权重 | 81.45 / 59.98 ms | 81.31 / 73.68 ms |
| 新训练，Fine 前像素收益 | **82.53 / 60.58 ms** | 82.04 / 75.53 ms |
| 新训练，Fine 后像素收益 | 81.73 / 63.71 ms | 81.07 / 80.27 ms |

同条件下，Fine 前 4 窗比旧 4 窗高 +1.08 点（95% 配对区间 [−0.18, +2.49]），比旧 8 窗高 +1.21 点（[−0.53, +2.95]）。Fine 后 4 窗相对 Fine 前 4 窗是 −0.80 点（[−2.45, +0.85]）。本轮监督对比基于 128 对训练图上 16,534 个有足够标注的根块。按开发集结果，预先锁定 Fine 前 4 窗作为四场景确认候选，权重校验值见记录。

[开发集效率原始数据](optimization/efficiency_dev.csv) · [训练目标对比](optimization/fine_dev_merged.json) · [节奏控制](optimization/pacing_control.json) · [冻结模型摘要](optimization/frozen_routers.sha256)

## 冻结候选四场景复核

开发集选定 Fine 前监督的 4 窗路线后冻结权重，在另一批四场景 240 对上单次确认。三个互斥的 80 对区间各在一张 3090 上运行，每对图像内交错测速。使用发布版 ETO 的 Fine 匹配置信过滤，以下指标只在此次同协议结果内比较。

| 方案 | AUC@5 / 10 / 20 | P50 / P90 ms | 实际窗口/根块 |
|---|---:|---:|---:|
| 直接 ETO | 54.93 / 69.91 / 81.92 | 34.95 / 38.79 | 0 |
| 旧路由 4 | 56.99 / 71.57 / 81.89 | 63.80 / 228.07 | 3.98 |
| 旧路由 8 | 56.45 / 71.52 / 81.92 | 76.71 / 115.22 | 7.98 |
| **新训练的路由 4** | **57.63 / 71.91 / 82.52** | **60.65 / 81.24** | **3.99** |

新路线相对旧 8 窗 P50 减少 20.9%，窗口约减半，AUC@20 高 0.60 点（95% 配对区间 [−1.28, +2.50]）。相对同预算旧 4 窗高 0.63 点（[−1.08, +2.28]）。较低时延在这轮确认中维持，精度增益仍有不确定性。锁定的 MegaDepth-1500 标准测试没有被用于本轮训练、选择或确认。

[确认原始结果](optimization/confirmation_merged.csv) · [配对分析](optimization/confirmation_merged.json)

![四场景确认结果](optimization/confirmation_merged.png)
