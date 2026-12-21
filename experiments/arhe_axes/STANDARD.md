# MegaDepth-1500 冻结评估

主对比与消融沿用 [冻结版本](GPU_LATENCY.md) 的发布版 ETO outdoor、mix31 局部头和学习型路由器。启动时逐个校验权重摘要。MegaDepth-1500 使用服务器已有的五个标准索引文件，各 300 对。测试场景 0015 和 0022 不出现在局部头及路由器训练清单中。全程只评估，权重和运行预算均在评估前固定。公开协议结果不替代此前四场景内部对照。

## 对比设计

- 主对比同时运行直接 ETO、固定 211 + Fine 和学习路由 8 + Fine。同一张卡上交错执行三种方案，计时输入已放入 GPU。前 10 对只作预热，报告单对 P50/P90。主表报告位姿 AUC@5/10/20，失败对也计入分母。
- 同预算对照使用固定空间分配和三个随机排列，同一图像对上匹配学习策略的动作直方图。因此三类策略不仅总窗口数相同，各个动作的执行次数也相同。这项消融检验把同样的动作分配给哪些根块是否重要。
- Stop、Loop、111、211 检验单次根更新、第二次根更新以及两级递归。路由预算记为每根块平均 4、8、12 窗的上限，画图时使用实际执行窗口。
- LoFTR 用官方 outdoor dual-softmax 权重。同样的图像裁剪尺寸与位姿计算，模型使用自己的灰度输入和匹配输出。计时在同一服务器的另一张 RTX 3090 上单独运行，吞吐口径与主表交错测速的调度不同。

图像中心裁剪和缩放至 640×480，位姿 RANSAC 阈值 0.25 px。ARHE 与 ETO 共用 Fine 和发布模型的匹配置信过滤。位姿 AUC 对每种方法按全部 1,500 对积分。配对区间按图像对重采样，仅描述这两个场景的样本不确定性。

## 复现

```bash
CUDA_VISIBLE_DEVICES=5 python -u standard_eval.py ../arhe_unroll18 --stage main
CUDA_VISIBLE_DEVICES=3 python -u standard_eval.py ../arhe_unroll18 --stage ablation --methods route8,fixed8,random0,random1,random2,stop,loop,111,route4,route12
CUDA_VISIBLE_DEVICES=5 python -u standard_loftr.py ../arhe_unroll18
python standard_summary.py standard main
python standard_summary.py standard ablation
python standard_summary.py standard loftr
python standard_plot.py standard
```

结果汇总器要求每种方法覆盖相同的 1,500 对，并验证每对的固定、随机和学习型路由执行窗口相同。服务器逐对结果位于 `arhe_axes/standard/`。
