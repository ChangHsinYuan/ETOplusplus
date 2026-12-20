# ETOplusplus

同设置自训 ETO 对比已完成。无 Fine 时 48.99 → 72.88，接同一个 Fine 时 75.32 → 78.15。211 与 222 给出更新深度消融。[E4 对比表与结果图](experiments/arhe_axes/E4.md)

> [当前路线 E0–E6](experiments/arhe_axes/README.md)：独立验证固定区域 Loop 和递归重裁，再做组合。下文是早期记录，原阶段编号与后续建议已被新路线取代。

> [组会讲稿与最新结论](experiments/arhe_recursive/MEETING.md) · P5/P6 已完成。同窗口数下缩小视野提高 3.51 点。下一步为 P7 跨尺度训练。以下保留本阶段记录。

[2026-12-19 · 重训证据与当时路线](experiments/arhe_recursive/AUDIT.md)

32→16 训练及 16→8 权重复用已复跑。两轮无 Fine 的 AUC@20 为 75.22。优先分离重新裁剪与额外计算的影响，再做跨尺度训练。下文保留原阶段记录。

[Three-step homography refinement](experiments/arhe_unroll/README.md) compares weight sharing with three separately parameterized updates. This experiment branch contains the local update module, training loop, evaluation interface, tests and aggregate development results.

The upstream ETO code, MegaDepth images, private caches and trained weights are external dependencies. No standard-test scores are reported for these variants.
