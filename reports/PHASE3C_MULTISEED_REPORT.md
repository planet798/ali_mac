# Phase 3C — Controlled LR Schedule, Post-Hoc Calibration & 3-Seed Verification (`slice_7d`)

> **Environment & Protocol**: AutoDL RTX 4090 (24 GB), Python `3.12.3`, PyTorch `2.8.0+cu128`, NumPy `2.3.2`, Git commit `1cb3d2f`.
> Chronological 1-Epoch streaming on `train-12..18` (`25,506,815` clicks, `6,231` steps, `batch_size=4096`, `large_hash` 4.78M vocab, `amp=true`, `deterministic=true`) → Full validation on `train-19` (`4,081,714` clicks, `58,952` valid `last` GAUC users).
> Post-hoc calibration fits strictly on the first 20% (`816,342` rows) of `train-19` in chronological order and evaluates on the held-out 80% tail (`3,265,372` rows). Frozen `data/test/test.parquet` remains untouched.

---

## 1. Controlled Diagnosis: Why Phase 3B Shifted Down by ~0.7 pt (`C0` vs `C1`)

Phase 3B (`reports/PHASE3_ABLATION_REPORT.md`) ran all 9 ablations with `lr_schedule=cosine (min_lr_ratio=0.05)` on AutoDL 4090 and showed a systemic drop in `last` GAUC (`0.7394–0.7424`) compared to Phase 2B (`constant`, Colab T4, `0.7449–0.7491`), while Raw `PCOC` improved from `0.73–0.86` to `0.98–1.02`.

Running a strictly paired controlled pair (`C0: constant` vs `C1: cosine 0.05`, same `MoAE` CAT16, same `seed=2026`, same 4090 and encoded shards) isolated the exact root cause:

### Table 1A — Full `train-19` Validation (`4,081,714` clicks)

| Run | LR Schedule | `last` GAUC | `last` AUC | `last` LogLoss | `last` PCOC | `last` QECE | `mta` GAUC | `linear` GAUC | `first` GAUC | `train_loss` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C0_MoAE_CAT16_s2026`** | `constant` | **0.753813** | **0.857904** | **0.069984** | 0.8134 | 0.003161 | **0.748191** | **0.750952** | 0.674540 | **0.225315** |
| **`C1_MoAE_CAT16_s2026`** | `cosine (0.05)` | 0.741700 | 0.845932 | 0.071061 | **1.0077** | **0.001392** | 0.731409 | 0.732971 | **0.679008** | 0.230855 |
| **Δ (`C0 − C1`)** | — | **+1.2112 pt** | **+1.1972 pt** | **−0.001076** | −0.1942 | +0.001769 | **+1.6782 pt** | **+1.7980 pt** | −0.4469 pt | −0.005540 |

- **Bit-for-bit determinism**: `C1` matched Phase 3B `p3_last_MoAE_cos_s2026` to 16 decimal places (`0.7417002374421211`).
- **Platform parity note**: Single-task `BASE` on 4090 (`0.736441`) matched Colab T4 (`0.736271`) within `0.017 pt`, whereas multi-task `MoAE_CAT16` scored higher on 4090 (`0.753813` vs `0.748546`, `+0.527 pt`) due to cross-architecture CUDA initialization and PyTorch `2.8.0+cu128` FP16/TF32 dynamics under high `emb_lr=0.04`. All Phase 3C comparisons are therefore strictly paired within the same AutoDL 4090 environment.

### Table 1B — Held-Out Tail Post-Hoc Calibration (`3,265,372` clicks)

| Run | Method | GAUC | AUC | LogLoss | PCOC | QECE | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1` (`cosine 0.05`) | Raw | 0.739153 | 0.845635 | 0.071013 | 1.0092 | 0.001432 | 0.001372 |
| `C1` (`cosine 0.05`) | Platt | 0.739153 | 0.845635 | 0.070934 | 1.0078 | 0.000621 | 0.000332 |
| `C0` (`constant`) | Raw | **0.751452** | **0.857843** | 0.069909 | 0.8145 | 0.003138 | 0.003140 |
| `C0` (`constant`) | LogitBias | **0.751452** | **0.857843** | 0.069547 | 1.0066 | 0.002567 | 0.002378 |
| **`C0` (`constant`)** | **Platt** | **0.751452** | **0.857843** | **0.069252** | **1.0066** | **0.000326** | **0.000343** |
| `C0` (`constant`) | Isotonic | 0.750975 | 0.857711 | 0.069267 | 1.0064 | 0.000245 | 0.000139 |

**Key Finding**:
1. Under 1-Epoch chronological streaming with severe cross-day OOV (`ad_feat0` 33.35%, `context_feat0` 49.74%) and `emb_lr_mult=10.0`, decaying LR to 5% on `train-17/18` starves late-day sparse embedding adaptation and costs **`−1.21 pt`** `last` GAUC.
2. **`constant LR + Platt` resolves the ranking–calibration tradeoff completely**: zero GAUC loss (`+1.23 pt` over `C1`), lowest LogLoss (`0.069252`, even beating Isotonic), PCOC restored from `0.8145` to `1.0066`, and **QECE reduced by 89.6%** (`0.003138 → 0.000326`, matching single-task `BASE`).
3. **`LogitBias` vs `Platt` reveals logit temperature distortion**: `LogitBias` fixes mean PCOC (`1.0066`) yet only reduces QECE by 18.2% (`0.003138 → 0.002567`), whereas 2-parameter `Platt` (`sigmoid(a*z + b)`) cuts QECE by 89.6% — proving constant-LR MAL causes both intercept shift and logit scale/temperature distortion.

---

## 2. Same-Platform 4090 Screening (`constant LR`, `seed=2026`)

| Variant (`constant`, `s2026`) | Full `last` GAUC | Δ vs `BASE` | Full `last` AUC | `mta` GAUC | `linear` GAUC | `first` GAUC | Raw PCOC | **Platt LogLoss** (80%) | **Platt PCOC** | **Platt QECE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BASE` | 0.736441 | `0.000` | 0.839992 | — | — | — | 1.0385 | 0.071516 | 1.0075 | **0.000266** |
| `MoAE_noCAT` | 0.750712 | +1.427 pt | 0.855038 | 0.743365 | 0.745357 | 0.670630 | 0.8483 | 0.069724 | 1.0063 | 0.000537 |
| `GatedMoAE_cat9` (no stop-grad) | 0.750584 | +1.414 pt | 0.855219 | 0.744884 | 0.747641 | 0.670308 | 0.7750 | 0.069587 | 1.0075 | 0.000531 |
| `MoAE_cat9` | 0.752859 | +1.642 pt | 0.856126 | 0.745940 | 0.749618 | 0.669108 | 0.8062 | 0.069452 | 1.0056 | 0.000555 |
| `GatedMoAE_sg` (`cat9`+gate+`stop_grad`) | 0.751987 | +1.555 pt | 0.857386 | 0.747981 | **0.751041** | 0.673476 | 0.7018 | **0.069165** | 1.0070 | 0.000449 |
| **`MoAE_CAT16`** (`C0`) | **0.753813** | **+1.737 pt** | **0.857904** | **0.748191** | 0.750952 | **0.674540** | 0.8134 | 0.069252 | 1.0066 | 0.000326 |

Screening decisions:
- **Drop `MoAE_noCAT`**: `MoAE_CAT16` beats `MoAE_noCAT` by `+0.310 pt` `last` GAUC and `+0.48–0.56 pt` on `mta/linear`, confirming the PyMAL paper's finding that Cartesian joint attribution helps representation learning.
- **Drop `GatedMoAE_cat9` (without `stop_grad_aux`)**: Under both `cosine` (`+0.114 pt`) and `constant` (`+0.140 pt` last, `+0.310 pt` mta, `+0.340 pt` linear, `+0.317 pt` first, `−0.000422` Platt LogLoss), `stop_grad_aux` strictly dominates naive gating.

---

## 3. 3-Seed Verification (`s2026, s2027, s2028`, `constant LR` + Platt)

### Table 3A — Per-Seed Metrics

| Model | Seed | Full `last` GAUC | Full `last` AUC | Held-out Platt LogLoss | Held-out Platt PCOC | Held-out Platt QECE |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `MoAE_CAT16` | 2026 | 0.753813 | 0.857904 | 0.069252 | 1.0066 | 0.000326 |
| `MoAE_CAT16` | 2027 | 0.752235 | 0.856251 | 0.069467 | 1.0085 | 0.000664 |
| `MoAE_CAT16` | 2028 | 0.752300 | 0.856737 | 0.069412 | 1.0062 | 0.000521 |
| `MoAE_cat9` | 2026 | 0.752859 | 0.856126 | 0.069452 | 1.0056 | 0.000555 |
| `MoAE_cat9` | 2027 | 0.750957 | 0.855398 | 0.069535 | 1.0070 | 0.000541 |
| `MoAE_cat9` | 2028 | 0.752412 | 0.857225 | 0.069273 | 1.0074 | 0.000524 |
| `GatedMoAE_sg` | 2026 | 0.751987 | 0.857386 | **0.069165** | 1.0070 | 0.000449 |
| `GatedMoAE_sg` | 2027 | **0.752936** | **0.857189** | **0.069262** | 1.0082 | 0.000680 |
| `GatedMoAE_sg` | 2028 | 0.752077 | 0.855745 | **0.069380** | 1.0068 | **0.000242** |

### Table 3B — 3-Seed Summary (`mean ± std`) & Paired Delta vs `MoAE_CAT16`

| Model | Full `last` GAUC | Paired ΔGAUC vs `CAT16` | Full `last` AUC | Platt LogLoss (Δ vs `CAT16`) | Platt QECE | Platt PCOC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MoAE_CAT16`** | **`0.752782 ± 0.000893`** | `0.0000` | **`0.856964`** | `0.069377` (`0.000000`) | `0.000504` | `1.0071` |
| **`GatedMoAE_sg`** | `0.752333 ± 0.000524` | `−0.0449 ± 0.1278 pt` | `0.856773` | **`0.069269` (`−0.000108`, 3/3 wins)** | **`0.000457`** | `1.0073` |
| `MoAE_cat9` | `0.752076 ± 0.000995` | `−0.0706 ± 0.0727 pt` | `0.856250` | `0.069420` (`+0.000043`) | `0.000540` | `1.0067` |

**3-Seed Verdict**:
- **Cross-seed std is `~±0.09 pt`** on 7-day streaming, explaining why single-seed deltas `<0.15 pt` are unreliable.
- On `last-click`, **`MoAE_CAT16` and `GatedMoAE_sg` are statistically tied on GAUC** (`−0.045 ± 0.128 pt`, beating `BASE` by `+1.59–1.63 pt`), while **`GatedMoAE_sg + Platt` wins 3/3 seeds on calibrated LogLoss (`−0.000108`)**, lowers Platt QECE (`0.000457` vs `0.000504`), and cuts cross-seed GAUC std by **41%** (`0.000524` vs `0.000893`).

---

## 4. `first-click` Stress Test: Opposite LR Schedule Dynamics

| Model (`first` primary, `lr=0.003, lamda=0.10, s2026`) | Schedule | Full `first` GAUC | `first` AUC | `first` Raw LogLoss | `first` Raw PCOC | Full Aux `last` GAUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `MoAE_allAux` | `cosine (0.05)` | 0.681109 | 0.815460 | 0.079503 | 1.0243 | 0.738002 |
| `GatedMoAE_allAux` | `cosine (0.05)` | **0.682837** (`+0.173 pt`) | **0.816002** | **0.079487** | 1.0543 | 0.739289 (`+0.129 pt`) |
| `MoAE_allAux` | `constant` | 0.676576 | 0.805816 | 0.082372 | 0.8626 | 0.746865 |
| `GatedMoAE_sg_allAux` | `constant` | 0.676287 (`−0.029 pt`) | 0.803939 | 0.081773 | **0.9783** | **0.749471** (`+0.261 pt`) |

- **Unified recency-vs-noise mechanism**: Unlike `last-click` (recency-dominated, where `constant` beats `cosine` by `+1.21 pt`), `first-click` marks the earliest touchpoint in multi-click journeys (higher attribution noise, weaker recency memorization), so `cosine` regularization beats `constant` by **`+0.45–0.65 pt`** and gated fusion adds `+0.173 pt` under `cosine`; under `constant`, `GatedMoAE_sg` maintains parity on `first` GAUC (`−0.029 pt`) while cutting Raw PCOC drift (`0.863 → 0.978`) and boosting the `last` aux head (`+0.261 pt` full val).

---

## 5. Complete Phase 3 Component Ledger (Honest Wins & Negative Results)

| Component / Idea | Verdict | Verified Evidence |
| --- | --- | --- |
| **`constant LR` (vs `cosine 0.05`) on `last-click`** | **KEEP (Major Win)** | `+1.2112 pt` last GAUC, `+1.68 / +1.80 pt` mta/linear GAUC |
| **Platt Post-Hoc Calibration (2-param)** | **KEEP (Major Win)** | 0 GAUC loss across 9/9 seeds; PCOC `0.70–0.85 → 1.006–1.008`; QECE `−85% to −90%` |
| **`GatedMoAE + stop_grad_aux`** | **KEEP (Co-finalist)** | Strictly beats ungated `stop_grad=False` across all 4 views on both schedules; 3-seed GAUC tie with `MoAE_CAT16`, 41% lower variance, 3/3 wins on Platt LogLoss & lower QECE, plus sample-wise gate interpretability |
| `MoAE_cat9` alone (valid 9-class CAT) | **Neutral (Cleanup)** | `−0.071 ± 0.073 pt` vs CAT16 (softmax naturally suppresses 7 empty classes) |
| `MoAE_seqFix` (empty-history gate + pos emb) | **Defer to Phase 4 Slice** | `+0.014 pt` globally (empty history is only 3.0% of rows; evaluate sliced in Phase 4) |
| `MoAE_dcnv2` (+FieldSENET) | **DROP (Negative)** | `−0.216 pt` last, `−0.40~0.55 pt` aux views under 1-Epoch `D=16` streaming |
| `MoAE_wAuxClip` (continuous weight scaling) | **DROP (Negative)** | `+0.004 pt` last, collapses `mta/linear` PCOC to `0.48 / 0.42` |

---

## 6. Locked Checkpoints Ready for Phase 4 (Local RTX 3050)

All three `s2026` checkpoints were re-trained with `--save-ckpt`, verified bit-for-bit identical to their uncheckpointed runs, and verified loadable locally (`weights_only=True`):
- `results/p3c_routeA/experiments/P3C_BASE_const_s2026/model.pt` (`293.6 MB`, Val GAUC `0.736441`)
- `results/p3c_routeA/experiments/P3C_MoAE_CAT16_ckpt_s2026/model.pt` (`296.3 MB`, Val GAUC `0.753813`)
- `results/p3c_routeA/experiments/P3C_GatedMoAE_sg_ckpt_s2026/model.pt` (`296.3 MB`, Val GAUC `0.751987`)
