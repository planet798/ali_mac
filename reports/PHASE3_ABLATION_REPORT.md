# Phase 3 `slice_7d` Ablation Report

**9 of 9 Phase 3 runs complete.**

## Table 1 — Last-click ablations

| Variant | Status | GAUC | LogLoss | PCOC | QECE | Runtime (s) | Peak VRAM (MiB) | ΔGAUC vs Phase 2B MoAE (pt) | ΔGAUC vs MoAE_cos (pt) | Paired reference | ΔGAUC vs pair (pt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 2B BASE | COMPLETE | 0.736271 | 0.071497 | 0.993285 | 0.000325 | 564.50 | 1,652.00 | — | — | — | — |
| Phase 2B MoAE | COMPLETE | 0.748546 | 0.071368 | 0.796172 | 0.003848 | 1,043.14 | 1,742.00 | — | — | — | — |
| Phase 2B MoAE_noCAT | COMPLETE | 0.749096 | 0.070728 | 0.856455 | 0.002752 | 988.23 | 1,714.00 | — | — | — | — |
| MoAE | COMPLETE | 0.741700 | 0.071061 | 1.007652 | 0.001392 | 379.00 | 1,974.00 | -0.6846 | +0.0000 | — | — |
| MoAE_cat9 | COMPLETE | 0.741570 | 0.071135 | 1.004724 | 0.001535 | 382.92 | 1,976.00 | -0.6977 | -0.0130 | MoAE | -0.0130 |
| GatedMoAE_cat9 | COMPLETE | 0.741237 | 0.071212 | 0.997985 | 0.001823 | 398.93 | 1,976.00 | -0.7309 | -0.0463 | MoAE_cat9 | -0.0333 |
| GatedMoAE_sg | COMPLETE | 0.742379 | 0.071034 | 0.976675 | 0.001756 | 394.54 | 1,976.00 | -0.6167 | +0.0679 | GatedMoAE_cat9 | +0.1142 |
| MoAE_wAuxClip | COMPLETE | 0.741612 | 0.071069 | 1.020516 | 0.001604 | 391.29 | 1,976.00 | -0.6935 | -0.0089 | MoAE_cat9 | +0.0042 |
| MoAE_seqFix | COMPLETE | 0.741709 | 0.071025 | 1.021282 | 0.001490 | 389.86 | 1,976.00 | -0.6837 | +0.0009 | MoAE_cat9 | +0.0140 |
| MoAE_dcnv2 | COMPLETE | 0.739414 | 0.071159 | 0.984440 | 0.001661 | 407.92 | 2,002.00 | -0.9133 | -0.2287 | MoAE_cat9 | -0.2156 |

`MoAE_seqFix` combines empty-history gating and positional embeddings. `MoAE_dcnv2` combines DCNv2 and field-wise SENET. Peak VRAM is PyTorch reserved memory.

## Table 2 — First-click stress test

| Variant | Status | GAUC | LogLoss | PCOC | QECE | Runtime (s) | Peak VRAM (MiB) | ΔGAUC vs first-click MoAE (pt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MoAE_allAux | COMPLETE | 0.681109 | 0.079503 | 1.024280 | 0.000923 | 392.34 | 1,976.00 | — |
| GatedMoAE_allAux | COMPLETE | 0.682837 | 0.079487 | 1.054288 | 0.001151 | 382.68 | 1,976.00 | +0.1729 |

## Table 3 — Post-hoc calibration

Each calibrator fits the first 20% of `train-19` in row order. All methods use the same held-out tail.

| Run | View | Fit rows | Held-out rows | Method | GAUC | AUC | LogLoss | PCOC | QECE | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3_last_MoAE_cos_s2026 | last | 816342 | 3265372 | Raw | 0.739153 | 0.845635 | 0.071013 | 1.009242 | 0.001432 | 0.001372 |
| p3_last_MoAE_cos_s2026 | last | 816342 | 3265372 | LogitBias | 0.739153 | 0.845635 | 0.071013 | 1.007890 | 0.001437 | 0.001380 |
| p3_last_MoAE_cos_s2026 | last | 816342 | 3265372 | Platt | 0.739153 | 0.845635 | 0.070934 | 1.007843 | 0.000621 | 0.000332 |
| p3_last_MoAE_cos_s2026 | last | 816342 | 3265372 | Isotonic | 0.738583 | 0.845482 | 0.070951 | 1.008043 | 0.000459 | 0.000232 |
| p3_last_GatedMoAE_cat9_cos_s2026 | last | 816342 | 3265372 | Raw | 0.739398 | 0.845407 | 0.071107 | 1.000113 | 0.001814 | 0.001805 |
| p3_last_GatedMoAE_cat9_cos_s2026 | last | 816342 | 3265372 | LogitBias | 0.739398 | 0.845407 | 0.071108 | 1.010683 | 0.001781 | 0.001783 |
| p3_last_GatedMoAE_cat9_cos_s2026 | last | 816342 | 3265372 | Platt | 0.739398 | 0.845407 | 0.070989 | 1.010117 | 0.000683 | 0.000335 |
| p3_last_GatedMoAE_cat9_cos_s2026 | last | 816342 | 3265372 | Isotonic | 0.739140 | 0.845275 | 0.070989 | 1.009924 | 0.000336 | 0.000173 |
| p3_last_MoAE_dcnv2_cos_s2026 | last | 816342 | 3265372 | Raw | 0.736559 | 0.844416 | 0.071126 | 0.986080 | 0.001684 | 0.001648 |
| p3_last_MoAE_dcnv2_cos_s2026 | last | 816342 | 3265372 | LogitBias | 0.736559 | 0.844416 | 0.071124 | 1.008326 | 0.001614 | 0.001570 |
| p3_last_MoAE_dcnv2_cos_s2026 | last | 816342 | 3265372 | Platt | 0.736559 | 0.844416 | 0.071024 | 1.008132 | 0.000646 | 0.000417 |
| p3_last_MoAE_dcnv2_cos_s2026 | last | 816342 | 3265372 | Isotonic | 0.736218 | 0.844265 | 0.071024 | 1.007998 | 0.000396 | 0.000135 |
