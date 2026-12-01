# Phase 3 `slice_7d` Ablation Report

**0 of 9 Phase 3 runs complete.**

## Table 1 — Last-click ablations

| Variant | Status | GAUC | LogLoss | PCOC | QECE | Runtime (s) | Peak VRAM (MiB) | ΔGAUC vs Phase 2B MoAE (pt) | ΔGAUC vs MoAE_cos (pt) | Paired reference | ΔGAUC vs pair (pt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 2B BASE | COMPLETE | 0.736271 | 0.071497 | 0.993285 | 0.000325 | 564.50 | 1,652.00 | — | — | — | — |
| Phase 2B MoAE | COMPLETE | 0.748546 | 0.071368 | 0.796172 | 0.003848 | 1,043.14 | 1,742.00 | — | — | — | — |
| Phase 2B MoAE_noCAT | COMPLETE | 0.749096 | 0.070728 | 0.856455 | 0.002752 | 988.23 | 1,714.00 | — | — | — | — |
| MoAE | PENDING | — | — | — | — | — | — | — | — | — | — |
| MoAE_cat9 | PENDING | — | — | — | — | — | — | — | — | MoAE | — |
| GatedMoAE_cat9 | PENDING | — | — | — | — | — | — | — | — | MoAE_cat9 | — |
| GatedMoAE_sg | PENDING | — | — | — | — | — | — | — | — | GatedMoAE_cat9 | — |
| MoAE_wAuxClip | PENDING | — | — | — | — | — | — | — | — | MoAE_cat9 | — |
| MoAE_seqFix | PENDING | — | — | — | — | — | — | — | — | MoAE_cat9 | — |
| MoAE_dcnv2 | PENDING | — | — | — | — | — | — | — | — | MoAE_cat9 | — |

`MoAE_seqFix` combines empty-history gating and positional embeddings. `MoAE_dcnv2` combines DCNv2 and field-wise SENET. Peak VRAM is PyTorch reserved memory.

## Table 2 — First-click stress test

| Variant | Status | GAUC | LogLoss | PCOC | QECE | Runtime (s) | Peak VRAM (MiB) | ΔGAUC vs first-click MoAE (pt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MoAE_allAux | PENDING | — | — | — | — | — | — | — |
| GatedMoAE_allAux | PENDING | — | — | — | — | — | — | — |

## Table 3 — Post-hoc calibration

Pending saved validation predictions.
