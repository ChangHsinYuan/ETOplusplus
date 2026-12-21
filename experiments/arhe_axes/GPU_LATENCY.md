# ARHE 单对推理加速

固定发布的 ETO outdoor 权重、ARHE mix 种子 31 和已拟合路由。局部估计迁到 GPU 批执行，本轮没有训练。测速以 GPU 上已准备好的图像为输入，包含 ETO、实际执行的局部更新和 Fine，计时前后同步，排除读图、归一化、原始灰度图装箱上传及位姿评分。

| 方案 | CPU 局部 P50 / P90（ms） | GPU 局部 P50 / P90（ms） | P50 加速 | 每根块局部窗口 |
|---|---:|---:|---:|---:|
| 直接 ETO | 36.04 / 43.19 | 34.90 / 42.00 | — | 0 |
| ARHE 111 + Fine | — | 171.17 / 228.55 | — | 21 |
| ARHE 211 + Fine | 2217.57 / 3147.67 | 190.75 / 235.64 | 11.6× | 22 |
| ARHE 路由 + Fine | 822.55 / 1141.16 | 107.67 / 120.95 | 7.6× | 8.00 |

B=1，各进程按顺序在同一对图里测各方案，跳过首对，匹配随后 12 对图。表中 CPU 局部实现与 GPU 局部实现分别在同一张 RTX 3090 上运行。此前另一张 3090 上旧实现为 2426 / 902 ms（211 / 路由），保留为历史记录。GPU 版数值以同轮直接 ETO 为参照，路由延迟约 3.1×，比固定 211 低 44%。P90 为这 12 对的描述性统计。GPU 版另多测了 7 对，19 对的 211 与路由 P50 分别为 194.52 与 113.41 ms。这里的直接 ETO 测法有 ARHE 流水线运行间隔，单独连续部署的结果见 [负载控制](LATENCY.md)。论文的 RTX 2080 Ti 数据采用另一测试协议。

![单对延迟，横条为 P50，圆点为 P90](fast/latency.png)

## 改动与开销来源

- 固定 211 的每个根块处理 2 个根窗口、4 个子窗口、16 个孙窗口，共 22 个。原来这些窗口各自走 CPU 裁剪与相关性计算。单对约有上百个有效根块，因此只有一次额外根循环也会伴随大量多尺度裁剪和匹配。
- [local_kernels.py](local_kernels.py) 将透视坐标、双线性采样和 uint8 插值舍入融合到 GPU kernel。[local_gpu.py](local_gpu.py) 批量计算源和目标窗口、NCC、共享 MLP 和 H 更新。GPU 稠密矩阵乘法后仍只取原来的 49 个候选。只计算候选的独立 Triton 版本在同 12 对上实测 218 / 122 ms（211 / 路由），因此默认保留 GPU 矩阵乘法。
- [fast_official.py](fast_official.py) 按路由实际跳过窗口。局部几何在 GPU 上，路由特征和预算分配仍走 CPU。窗口预算保持约 8，固定 211 保持 22。
- [fast_check.py](fast_check.py) 在 192 个根块上核对 CPU 与 GPU。四批描述子 MAE 为 0.000060–0.000323，递归投影点误差中位数为 0.00017–0.01089 px。个别点有较大的偏差，四批最大值为 3.38 px。

## 240 对精度复核

同一批四场景图像、相同查询点和权重。区间为按图像对配对重采样的 95% 区间，反映此评估集上的不确定性。

| 方案 | CPU 局部 AUC@20 | GPU 局部 AUC@20 | GPU − CPU [95% 区间] |
|---|---:|---:|---:|
| 直接 ETO | 81.26 | 81.26 | 0.00 [0.00, 0.00] |
| ARHE 111 + Fine | 81.45 | 81.18 | −0.28 [−0.74, +0.15] |
| ARHE 211 + Fine | 82.17 | 82.35 | +0.18 [−0.86, +1.01] |
| ARHE 路由 + Fine | 82.26 | 83.25 | +0.99 [+0.31, +1.89] |

GPU 路由相对同轮直接 ETO 为 +1.99 点，95% 区间 [−0.19, +4.13]。不同后端会产生小的亚像素差异，并可能改变个别根块的离散路由。逐对原始结果见 [GPU CSV](fast/official0.csv) 与 [CPU CSV](free/official_hybrid.csv)，汇总见 [quality.json](fast/quality.json)。

## 复现

使用服务器既有实验环境与同一权重。从本目录启动，GPU 编号按实际机器选择。

```bash
mkdir -p fast
CUDA_VISIBLE_DEVICES=5 ARHE_BATCH=1 python -u fast_official.py ../arhe_unroll18 0 1 20 bench >fast/dense_b1.log 2>&1
CUDA_VISIBLE_DEVICES=5 ARHE_BATCH=1 ARHE_NCC=sparse python -u fast_official.py ../arhe_unroll18 0 1 20 bench >fast/sparse_b1.log 2>&1
CUDA_VISIBLE_DEVICES=5 python -u fast_official.py ../arhe_unroll18 0 1 60 >fast/official0.log 2>&1
python fast_summary.py
python fast_plot.py
```

同卡 CPU 参考以原有 [eto_pipeline_benchmark.py](eto_pipeline_benchmark.py) 执行 `../arhe_unroll18 1 13`，原始记录见 [old_gpu5_b1.log](fast/old_gpu5_b1.log)。

精度复核复用先前冻结的 240 对、四场景发布权重迁移划分，只做评估。取样时排除了本地 train128、dev240 和 test1500 清单中的场景。耗时和窗口数的原始记录见 [fast](fast/)。
