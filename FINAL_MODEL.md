# Final model of phase 2 (frozen before stage B)

This file freezes the proposed model **before** it is evaluated on the official UCI HAR test set (stage B). It was committed before any stage-B run; nothing in the architecture or the training recipe below may change afterwards. The selection used only subject-wise 5-fold cross-validation on the 21 official training subjects (notebook `03_seleksi_metode_usulan.ipynb`); the official test set was not loaded in stage A.

## 1. Specification: `A5_it100k` (architecture `M3e2e` in `src/models_proposed.py`)

**Input** (one window of 128 samples at 50 Hz, official `Inertial Signals`):
- dynamic stream: `body_acc` xyz + `body_gyro` xyz (6 channels), each centred per window and channel ($x_c-\bar x_c$);
- gravity stream: $g=\text{total\_acc}-\text{body\_acc}$ (3 channels), **not** centred;
- no hand-crafted features (the 40 statistical features of M0 and the tilt angles are not used).

**Network** (TF-style SAME padding everywhere, max-pool padding with $-\infty$):

| Block | Operation | Output |
|---|---|---|
| multi-scale conv | 3 parallel Conv1d(6 → 64, k = 4 / 16 / 32), concat, ReLU | 192 × 128 |
| squeeze-excitation | $s=\sigma(W_2\,\mathrm{ReLU}(W_1\,\mathrm{GAP}(h)))$ with $W_1$: 192→24, $W_2$: 24→192; output $h_c s_c$ | 192 × 128 |
| pooling | MaxPool(4) | 192 × 32 |
| recurrent | BiGRU(192 → 2 × 64) over the 32 time steps | 128 × 32 |
| temporal pooling | [mean over time, max over time] | 256 |
| gravity stream | Conv1d(3 → 32, k = 16) → ReLU → mean over time | 32 |
| head (= M0 head) | concat (288) → Linear(288, 1024) → ReLU → Dropout(p = 0.95) → Linear(1024, 6) | 6 |

Parameters: **432,318** (M0: 6,489,674). Forward FLOPs per window: **12.42 M** (6.21 M MACs, `torch.utils.flop_counter`); M0: 17.76 M.
Initialisation: Conv1d/Linear truncated normal ($\sigma=0.01$, bias 0.01) as in M0; GRU PyTorch default.

**Training recipe** (= M0 recipe, `src/train_proposed.py`): Adam ($\eta=5\cdot10^{-4}$, $\beta=(0.9,0.999)$, $\epsilon=10^{-8}$), batches of 200 drawn with replacement, **100,000 iterations**, summed cross-entropy $+\,5\cdot10^{-4}(\lVert W_1\rVert^2/2+\lVert b_1\rVert^2/2)$ on the first head layer only, no augmentation, no label smoothing, TF32 on. Reported model = **last iteration** (main); best-validation checkpoint (validation subjects 1, 11, 21, 30) as secondary.

## 2. Why this model

1. **Stage A** (10 candidates, 50k iterations, seed 0 per fold): all candidates were within ~2 points of each other, while the fold-to-fold standard deviation was ~3 points (fold 2 = subjects 5, 14, 21, 27 is hard for every model). Best mean: A5 (95.80 ± 2.77, SE 1.24); 7 of 10 candidates were within 1 SE, and the lightest of them was A1 (M0 with [GAP, GMP]).
2. **Refinement** (one round, 8 configurations for the two best candidates, A5 and A4): training A5 for 100k iterations gave the highest CV accuracy of all 18 configurations, **96.61 ± 1.88** (SE 0.84), and the lowest Sitting→Standing / Standing→Sitting error rates (4.3 % / 4.4 %, vs 8.9 % / 8.7 % for M0 = A0). Augmentation did not help A5 (94.60), and no A4 setting exceeded 95.17.
3. **1-SE rule over all 18 CV-evaluated configurations:** threshold 96.61 − 0.84 = 95.76; equivalent: A5_it100k, A5_it30k (96.13) and A5 at 50k (95.80). These are the same architecture with three training lengths, so FLOPs and parameters tie and the configuration with the highest CV mean is chosen (rule in `src/cv.py`; decisions D35–D37 in `DECISIONS.md`). 100k iterations is also the recipe of M0, so stage B compares directly with the phase-1 M0 runs.
4. **Caveat (written before the test):** with one seed per fold, the paired per-fold difference to M0 (A0) is +1.60 points on average but ranges from −2.34 to +7.17 across folds (sd 3.52). The CV evidence that the final model beats M0 is therefore weak; stage B decides.

## 3. CV results of all configurations (5-fold subject-wise CV, last iteration)
Accuracy and macro F1 in %; error rates in % of the true class, pooled over the 5 folds. Iterations and learning rate as trained.

| Config | Description | Params | MFLOPs | Iter. | lr | CV acc (mean ± std) | SE | Macro F1 | Sit→Stand | Stand→Sit | Walk→Down |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A5_it100k** | **A5, 100k iterations (final)** | 432,318 | 12.42 | 100k | 5e-4 | **96.61 ± 1.88** | 0.84 | 97.00 | 4.28 | 4.44 | 0.16 |
| A5_it30k | A5, 30k iterations | 432,318 | 12.42 | 30k | 5e-4 | 96.13 ± 3.06 | 1.37 | 96.48 | 4.04 | 4.95 | 2.04 |
| A5 | end-to-end: M3 without hand-crafted features + BiGRU | 432,318 | 12.42 | 50k | 5e-4 | 95.80 ± 2.77 | 1.24 | 96.10 | 4.67 | 4.95 | 2.04 |
| A4 | M3 + augmentation (scale, time-warp, jitter) + label smoothing | 508,350 | 6.48 | 50k | 5e-4 | 95.54 ± 3.24 | 1.45 | 95.80 | 6.30 | 9.53 | 0.24 |
| A5_lr1e-3 | A5, lr 1e-3 | 432,318 | 12.42 | 50k | 1e-3 | 95.44 ± 2.47 | 1.10 | 95.76 | 5.99 | 4.22 | 2.04 |
| A2b | M2-lite = M1 + 3 tilt angles + 3 mean-gravity features | 474,698 | 5.73 | 50k | 5e-4 | 95.43 ± 3.06 | 1.37 | 95.67 | 6.22 | 9.02 | 1.63 |
| A1 | M1 = M0 with [GAP, GMP] instead of flatten | 468,554 | 5.71 | 50k | 5e-4 | 95.40 ± 3.19 | 1.43 | 95.66 | 6.14 | 8.44 | 1.14 |
| A4n | M3 + augmentation without time-warp + label smoothing | 508,350 | 6.48 | 50k | 5e-4 | 95.39 ± 3.51 | 1.57 | 95.66 | 7.47 | 9.39 | 0.00 |
| A3d | M3 + second MS-SE block with residual | 1,156,950 | 88.28 | 50k | 5e-4 | 95.23 ± 3.77 | 1.69 | 95.65 | 6.53 | 5.60 | 2.04 |
| A4_lr1e-3 | A4, lr 1e-3 | 508,350 | 6.48 | 50k | 1e-3 | 95.17 ± 3.22 | 1.44 | 95.35 | 6.92 | 9.32 | 0.00 |
| A4_it100k | A4, 100k iterations | 508,350 | 6.48 | 100k | 5e-4 | 95.02 ± 3.37 | 1.51 | 95.28 | 7.00 | 11.35 | 0.08 |
| A0 | M0 Ignatov (flatten + 40 features) | 6,489,674 | 17.76 | 50k | 5e-4 | 95.00 ± 3.31 | 1.48 | 95.31 | 8.94 | 8.66 | 0.24 |
| A4_lr2.5e-4 | A4, lr 2.5e-4 | 508,350 | 6.48 | 50k | 2.5e-4 | 94.88 ± 3.61 | 1.62 | 95.22 | 7.08 | 11.14 | 0.00 |
| A4_it30k | A4, 30k iterations | 508,350 | 6.48 | 30k | 5e-4 | 94.83 ± 3.28 | 1.46 | 95.22 | 6.69 | 11.57 | 0.08 |
| A5_aug | A5 + augmentation of A4 + label smoothing 0.1 | 432,318 | 12.42 | 50k | 5e-4 | 94.60 ± 3.09 | 1.38 | 95.01 | 7.70 | 11.06 | 0.16 |
| A3 | M3 = M2 with multi-scale conv (k 4/16/32) + SE | 508,350 | 6.48 | 50k | 5e-4 | 94.18 ± 2.80 | 1.25 | 94.66 | 8.63 | 8.88 | 0.82 |
| A2 | M2 = M1 + gravity stream + 3 tilt angles | 505,962 | 6.18 | 50k | 5e-4 | 93.70 ± 4.00 | 1.79 | 94.17 | 9.02 | 9.24 | 2.12 |
| A3h | M3 with head dropout 0.5 | 508,350 | 6.48 | 50k | 5e-4 | 93.48 ± 4.02 | 1.80 | 93.92 | 9.25 | 9.75 | 2.04 |

## 4. Stage-B protocol (fixed now)
Protocol C (train 17 subjects, validation {1, 11, 21, 30}, official test 9 subjects), 100k iterations, seeds 0–4:
- **M0**: phase-1 runs `C_correct_w128_s0..4` (same recipe, reused);
- **ablation chain** M1 → M2 → M3 → final, same recipe, 5 seeds each (`results/phase2/stageB_runs.json`);
- **final model**, 5 seeds; significance vs M0 paired by seed (McNemar per seed, paired t-test on the 5 accuracies);
- efficiency: parameters, FLOPs, batch-1 latency on CPU/GPU (model only and end-to-end), GPU throughput;
- precision control: final model, seed 0, TF32 off;
- 1-second windows: final model on dataset P with $W=50$ (3 seeds; last iteration and max-over-test) vs `P_author_w50`.
