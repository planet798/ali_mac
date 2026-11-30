# Phase 2B `slice_7d` Baseline Report

**0 of 8 runs complete.**

## Table 1 — Primary target (`last`) validation (`train-19`)

| Model / Variant | Aux Views | lamda | Params | AUC | GAUC | ΔGAUC vs BASE (pt) | LogLoss | PCOC | QECE | ECE | Train Time (s) | Throughput (samp/s) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BASE (PENDING) | — | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| ShareBottom (PENDING) | first, mta, linear | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| MMoE (PENDING) | first, mta, linear | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| PLE (PENDING) | first, mta, linear | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| NATAL (PENDING) | first, mta, linear, cartesian | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| MoAE (PENDING) | first, mta, linear, cartesian | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| MoAE_noCAT (PENDING) | first, mta, linear | 0.30 | — | — | — | — | — | — | — | — | — | — | — |
| MoAE_woMAL (PENDING) | first, mta, linear, cartesian | 0.00 | — | — | — | — | — | — | — | — | — | — | — |

Peak VRAM is PyTorch's peak reserved memory.

## Table 2 — Multi-view GAUC

| Model / Variant | last (Primary) | first (Aux) | mta (Aux) | linear (Aux) |
| --- | ---: | ---: | ---: | ---: |
| BASE | — | — | — | — |
| ShareBottom | — | — | — | — |
| MMoE | — | — | — | — |
| PLE | — | — | — | — |
| NATAL | — | — | — | — |
| MoAE | — | — | — | — |
| MoAE_noCAT | — | — | — | — |
| MoAE_woMAL | — | — | — | — |

Auxiliary GAUC is shown for views with auxiliary supervision.

## Automated verification checks

- **PENDING** Protocol comparison requires two completed runs.
- **PENDING** `MoAE > NATAL > PLE/MMoE > ShareBottom > BASE`
- **PENDING** `MoAE > MoAE_noCAT`
- **PENDING** `MoAE > MoAE_woMAL`
- **PENDING** `MoAE_woMAL ≈ BASE (within 0.10 GAUC pt)`

The requested ranking check uses strict inequalities. The paper reports a tie between MMoE and ShareBottom at the printed last-click GAUC precision.

Phase 2B uses seven training days (`train-12` through `train-18`) with `large_hash` and validates on `train-19`. Paper Table 4 used 20 training days with full `vocab` encoding and scored `test.parquet`. [MAC paper](https://arxiv.org/html/2603.02184v1#S6)
