# Three-step local homography refinement

This standalone experiment branch compares the same three residual updates with one set of weights or three. The pre-trained global matcher and earlier local updates are frozen. Each step re-samples native grayscale pixels via the current transform, computes local correlation features, estimates an eight-parameter residual, and composes it on the right. The OpenCV sampling location is detached. Later projection losses still propagate through the matrix products.

## Development results

MegaDepth development split, 240 directed pairs from four held-out scenes. Values are pose AUC in percent. “Fine” reuses the official ETO local refinement features and accepts the 16 query locations of each selected cell without a second confidence filter. The old three-step initializer is common to every row except direct Fine.

| Path | AUC@5 | AUC@10 | AUC@20 | AUC@20, 239 unordered pairs |
| --- | ---: | ---: | ---: | ---: |
| Direct Fine | 48.10 | 63.88 | 75.32 | 75.33 |
| Initializer + Fine | 49.59 | 66.21 | 77.89 | 77.84 |
| Original H once + Fine | 52.07 | 67.29 | 77.98 | 77.96 |
| Original H three times + Fine | 54.22 | 68.87 | 79.45 | 79.40 |
| Jointly trained shared head + Fine | 52.11 | 67.71 | 78.83 | 78.77 |
| Jointly trained independent heads + Fine | 51.88 | 66.54 | 78.18 | 78.12 |

The shared version has 12,985 trainable parameters versus 38,955 in the stack. Both execute three crops and head passes. This controls the forward operation count, not total training time or peak memory. The shared minus independent AUC@20 difference after Fine is +0.65 points, with a 95% paired interval of [−0.91, +2.24]. The best observed configuration exceeds initializer + Fine by 1.56 points [−0.53, +3.51]. These intervals use 2,000 pair resamples. They exclude seed and scene variation. No new blind test was run.

The local experiment used a fixed 128-pair training sample. We checked scene IDs and image hashes for train/development/test separation and repeated reporting after removing a reversed development pair. The development set has been inspected during model selection. See results.json for the full aggregate table. Metric order is AUC@5, AUC@10, AUC@20, deduplicated AUC@20, and percent of ground-truth-valid points below 1 px. T and A denote translation and affine controls. H1–H3 reuse the original complete-H model. L refers to an older mask-trained control. rawFine is the old initializer with Fine.

## Running the code

Use Python 3.10 with PyTorch 2.5, NumPy and OpenCV. Run these commands in this directory.

```sh
python -m unittest -v
python train.py CACHE shared shared.pt
python train.py CACHE stack stack.pt
python evaluate.py CACHE initial
python evaluate.py CACHE shared --checkpoint shared.pt
python evaluate.py CACHE stack --checkpoint stack.pt
```

The smoke tests are self-contained. The remaining commands require your own prepared inputs and weights. Supply a fresh output path. The experiment uses seed 1218, AdamW at 0.0004, four epochs, up to 192 cells per step, gradient clipping at 1, and projection loss weights [0.64, 0.8, 1]. Errors are clipped at 16 pixels. The unused acceptance head stays frozen.

## Cache and host interface

- split_ids.json contains train128, dev240 and test1500 arrays of [scene, pair_key, source_sha256, target_sha256]. Use consistent identifiers and hashes computed from the actual source files. The runner checks the supplied manifest and cached keys. It does not rehash files automatically.
- H.pt stores a tuple of the initial MaskHead state dictionary and its ordered or sorted list of training keys.
- train000.pt through train031.pt and val000.pt through val059.pt store four pairs each. Each dictionary has keys and img. img is a list of pairs of native grayscale uint8 tensors cropped to the 4:3 field of view. Do not resize them before local sampling.
- learned/train0.pt and subsequent unpadded indices, likewise learned/val0.pt etc., store (ids, M, features, use, mask, gt, keys). The two mask fields are ignored. ids indexes a row-major 15×20 lattice with a 300-cell offset per pair. M has shape [N,3,3] and maps normalized source-cell coordinates into the 640×480 target frame. Given a pixel-space H, use M = H @ frame(ids). The source frame is 32 px wide. The 16 query offsets per axis grid are 5, 13, 21 and 29 px. gt has shape [N,16,2], with negative x for invalid entries. features is the [N,64,54] output of arhe.feature(sample['img'], ids, M). Only the first step is cached. Select cells by initial confidence above 0.4. Training requires at least two valid points per cell.
- evaluate.py computes geometric accuracy locally. For pose AUC supply --adapter MODULE with a pose_errors(batch_index, ids, projected_xy, pair_keys) function returning four angular errors in degrees. Failure is positive infinity. Use identical ordering and seeds for matched controls. For the Fine rows, insert the predictions at the matched source positions before window quantization, verify the centers after clamping and quantization to odd pixels, then run the host Fine module. The host-specific adapter and dataset are not bundled.

Reference implementation for the upstream matcher: [ETO_open](https://github.com/xuanlanxingkongxia/ETO_open).
