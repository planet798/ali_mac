# Phase 2B `slice_7d` Baseline Report

**8 of 8 runs complete.**

## Table 1 — Primary target (`last`) validation (`train-19`)

| Model / Variant | Aux Views | lamda | Params | AUC | GAUC | ΔGAUC vs BASE (pt) | LogLoss | PCOC | QECE | ECE | Train Time (s) | Throughput (samp/s) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BASE | — | 0.30 | 76,949,618 | 0.840853 | 0.736271 | +0.000 | 0.071497 | 0.993285 | 0.000325 | 0.000357 | 458.63 | 55,614.99 | 1,652.00 |
| ShareBottom | first, mta, linear | 0.30 | 77,079,512 | 0.849472 | 0.745413 | +0.914 | 0.071019 | 0.836560 | 0.002969 | 0.003160 | 489.54 | 52,103.18 | 1,656.00 |
| MMoE | first, mta, linear | 0.30 | 77,168,608 | 0.849501 | 0.745570 | +0.930 | 0.071672 | 0.759022 | 0.004083 | 0.004129 | 522.38 | 48,828.17 | 1,664.00 |
| PLE | first, mta, linear | 0.30 | 77,427,808 | 0.847230 | 0.744877 | +0.861 | 0.071412 | 0.846977 | 0.003153 | 0.003204 | 570.47 | 44,711.72 | 1,712.00 |
| NATAL | first, mta, linear, cartesian | 0.30 | 77,231,016 | 0.848820 | 0.745917 | +0.965 | 0.071962 | 0.730102 | 0.004573 | 0.004588 | 528.95 | 48,221.25 | 1,658.00 |
| MoAE | first, mta, linear, cartesian | 0.30 | 77,666,386 | 0.851235 | 0.748546 | +1.228 | 0.071368 | 0.796172 | 0.003848 | 0.004010 | 597.07 | 42,720.13 | 1,742.00 |
| MoAE_noCAT | first, mta, linear | 0.30 | 77,514,048 | 0.851846 | 0.749096 | +1.283 | 0.070728 | 0.856455 | 0.002752 | 0.002850 | 560.99 | 45,467.50 | 1,714.00 |
| MoAE_woMAL | first, mta, linear, cartesian | 0.00 | 77,666,386 | 0.840291 | 0.736015 | -0.026 | 0.071599 | 0.982201 | 0.000358 | 0.000500 | 606.90 | 42,028.23 | 1,742.00 |

Peak VRAM is PyTorch's peak reserved memory.

## Table 2 — Multi-view GAUC

| Model / Variant | last (Primary) | first (Aux) | mta (Aux) | linear (Aux) |
| --- | ---: | ---: | ---: | ---: |
| BASE | 0.736271 | — | — | — |
| ShareBottom | 0.745413 | 0.672801 | 0.741352 | 0.743157 |
| MMoE | 0.745570 | 0.670675 | 0.740351 | 0.743571 |
| PLE | 0.744877 | 0.673525 | 0.739311 | 0.742668 |
| NATAL | 0.745917 | 0.670608 | 0.738440 | 0.741403 |
| MoAE | 0.748546 | 0.672971 | 0.741739 | 0.745390 |
| MoAE_noCAT | 0.749096 | 0.673608 | 0.740643 | 0.744032 |
| MoAE_woMAL | 0.736015 | — | — | — |

Auxiliary GAUC is shown for views with auxiliary supervision.

## Automated verification checks

- **PASS** Completed runs share the same seed, batch size, AMP, determinism, hash buckets, and validation shards.
- **DIFFERS** `MoAE > NATAL > PLE/MMoE > ShareBottom > BASE`
- **DIFFERS** `MoAE > MoAE_noCAT`
- **MATCH** `MoAE > MoAE_woMAL`
- **MATCH** `MoAE_woMAL ≈ BASE (within 0.10 GAUC pt)`

The requested ranking check uses strict inequalities. The paper reports a tie between MMoE and ShareBottom at the printed last-click GAUC precision.

Phase 2B uses seven training days (`train-12` through `train-18`) with `large_hash` and validates on `train-19`. Paper Table 4 used 20 training days with full `vocab` encoding and scored `test.parquet`. [MAC paper](https://arxiv.org/html/2603.02184v1#S6)
