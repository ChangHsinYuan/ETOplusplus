# ETOplusplus

[2026-12-19 · 最新路线与重训证据](experiments/arhe_recursive/AUDIT.md)

32→16 训练及 16→8 权重复用已复跑。两轮无 Fine 的 AUC@20 为 75.22。优先分离重新裁剪与额外计算的影响，再做跨尺度训练。下文保留原阶段记录。

[Three-step homography refinement](experiments/arhe_unroll/README.md) compares weight sharing with three separately parameterized updates. This experiment branch contains the local update module, training loop, evaluation interface, tests and aggregate development results.

The upstream ETO code, MegaDepth images, private caches and trained weights are external dependencies. No standard-test scores are reported for these variants.
