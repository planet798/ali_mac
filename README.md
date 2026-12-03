# Multi-Attribution Ad CVR Prediction on Alimama MAC (PyMAL Reproduction & Engineering Study)

End-to-end industrial post-click CVR ranking, multi-attribution learning (MAL), post-hoc calibration, and error/interpretability analysis on the **2026 Alimama MAC** benchmark (`arXiv:2603.02184`), implemented cleanly in PyTorch with strict chronological evaluation, anti-leakage guards, and **77 passing unit tests**.

## Highlights & Key Findings

1. **Data-Driven EDA ([Phase 1 Report](reports/PHASE1_EDA_REPORT.md))**:
   - Verified strict **post-click CVR** setup (4 attribution views on `train-19`: `last` 1.69%, `first` 1.86%, `mta` 4.63%, `linear` 5.49%; `85–88%` of `mta/linear` positives carry fractional weights in `(0, 1)` and multi-order clicks exceed `1.0`).
   - Identified the true **3.00% empty purchase-history sentinel** (`dbee74ee5fbf`, with all 40 multimodal slots equal to `0.0`), proved **7 of 16 Cartesian attribution classes are structurally empty** (only 9 valid classes), and measured severe cross-day OOV (`ad_feat0` 33.35%, `context_feat0` 49.74%, `user_id` 16.69%).
2. **PyMAL 6-Model Reproduction & Vectorized Evaluation ([Phase 2B Report](reports/PHASE2B_BASELINE_REPORT.md))**:
   - Reproduced `BASE`, `ShareBottom`, `MMoE`, `PLE`, `NATAL`, and `MoAE` (+ `MoAE_noCAT` and `MoAE_woMAL` ablations) on `slice_7d` (`train-12..18`, **25.51M clicks**, 1-Epoch chronological streaming → `train-19` **4.08M clicks**).
   - Pure-NumPy vectorized `compute_gauc` delivers a **210.4× speedup** over loop evaluation with `8.88e-16` max error.
   - Confirmed MAL gains come strictly from multi-attribution supervision (`MoAE_woMAL` matches `BASE` within `−0.026 pt`), while exposing **14–27% severe calibration under-estimation** (`PCOC = 0.73–0.86`, `QECE` degraded ~10×) across all MAL models.
3. **LR Schedule Diagnosis, Platt Calibration & 3-Seed Verification ([Phase 3B](reports/PHASE3_ABLATION_REPORT.md) · [Phase 3C Report](reports/PHASE3C_MULTISEED_REPORT.md))**:
   - **Controlled LR discovery (`C0` vs `C1`)**: Under 1-Epoch streaming with high cross-day OOV and `emb_lr_mult=10`, `cosine` decay (`min_lr=0.05`) starves late-day embedding updates and loses **`−1.21 pt`** `last` GAUC (`−1.68 / −1.80 pt` on `mta/linear`), whereas on noisy `first-click` it acts as regularization (`+0.45–0.65 pt`).
   - **`constant LR + 2-parameter Platt` resolves the ranking–calibration tradeoff**: Zero GAUC loss, restores PCOC from `0.70–0.85` to `1.006–1.008`, and cuts **QECE by 85–91%** across all 9 multi-seed runs. Platt slope $a \approx 0.83–0.85$ (vs `BASE` `0.969`) quantitatively proves constant-LR multi-task training causes **logit temperature stretching ($T \approx 1.17–1.21$)** rather than pure intercept drift.
   - **`GatedMoAE_sg` (sample-wise gated fusion + `stop_grad_aux` + 9-class CAT)**: Consistently outperforms naive gating without gradient isolation across all 4 views on both schedules; statistically ties `MoAE_CAT16` on 3-seed `last` GAUC (`−0.045 ± 0.128 pt`) with **41% lower seed variance**, wins **3/3 seeds on Platt LogLoss** (`−0.000108`), and yields lower Platt QECE (`0.000457` vs `0.000504`).
   - **Documented negative results**: `DCNv2 + FieldSENET` (`−0.216 pt`), `aux_clip` continuous-weight loss scaling (collapses `mta/linear` PCOC to `0.42–0.48`), and `cat9` alone (`−0.071 ± 0.073 pt`).
4. **Error Analysis, Gate Interpretability & One-Shot Frozen Test ([Phase 4A](reports/PHASE4_ERROR_ANALYSIS.md) · [Phase 4B Report](reports/PHASE4_FINAL_TEST_REPORT.md))**:
   - **Slice wins**: MAL delivers its largest gains on **cold/tail ads (`ad_frequency 1–5`, 51% of traffic: `+2.23 pt` GAUC, `+2.51 pt` AUC)** and short journeys (`1` click `+3.70 pt` AUC, `2–5` clicks `+2.70 pt` GAUC); `GatedMoAE_sg` beats both `BASE` (`+2.20 pt`) and `MoAE_CAT16` (`+0.166 pt`) on the **3.00% empty-history cold-start slice** and leads all 5 metrics on head ads (`51+`).
   - **Autonomous gate specialization**: Without manual priors, `GatedMoAE_sg` suppresses early layers (`L0/L1 ≈ 0.00–0.02`) and opens final layer `L2` in the exact EDA signal-to-noise order (`mta = 0.977`, `cartesian9 = 0.050`, `linear = 0.015`, noisy `first = 0.004`), dynamically boosting `cartesian9` (`+44%` to `+108%`) and `linear` (`+70%` to `+199%`) on empty-history and positive conversions.
   - **Frozen `test.parquet` (4.06M clicks, Day 20 = T+2 without Day-19 refit)**: Exposes a sharp **T+1 vs T+2 temporal staleness cliff** for high-LR multi-task streaming models (`MoAE_CAT16 −2.23 pt` vs `BASE −0.25 pt` overall, while `MoAE_CAT16 + Platt` still beats `BASE` on persistent `51+` head ads by `+0.61 pt` AUC and 4.7× lower QECE), empirically motivating daily/online T+1 refitting; zero-leakage cross-day Platt cuts test QECE by **36.5–67.5%** on all 3 models.

---

## Core Experimental Results (`slice_7d`, AutoDL RTX 4090, `constant LR`)

### 1. 3-Seed Validation (`train-19`, 4.08M clicks) & Held-Out Platt Calibration (80% tail, 3.27M clicks)

| Model (`s2026 / 2027 / 2028`) | Full `last` GAUC | Δ vs `BASE` | Full `last` AUC | Held-Out Platt LogLoss | Held-Out Platt PCOC | Held-Out Platt QECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` (`s2026` 4090 anchor) | `0.736441` | `0.000` | `0.839992` | `0.071516` | `1.0075` | `0.000266` |
| **`MoAE_CAT16`** (3-seed) | **`0.752782 ± 0.000893`** | **`+1.634 pt`** | **`0.856964`** | `0.069377` | `1.0071` | `0.000504` |
| **`GatedMoAE_sg`** (3-seed) | `0.752333 ± 0.000524` | `+1.589 pt` | `0.856773` | **`0.069269` (3/3 wins)** | `1.0073` | **`0.000457`** |
| `MoAE_cat9` (3-seed) | `0.752076 ± 0.000995` | `+1.564 pt` | `0.856250` | `0.069420` | `1.0067` | `0.000540` |

### 2. Controlled LR Schedule & Calibration Breakdown (`MoAE_CAT16`, `s2026`, held-out 80% tail)

| Setting | GAUC | AUC | LogLoss | PCOC | QECE | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1` (`cosine 0.05`) Raw | 0.739153 | 0.845635 | 0.071013 | 1.0092 | 0.001432 | 0.001372 |
| `C0` (`constant`) Raw | **0.751452** | **0.857843** | 0.069909 | 0.8145 | 0.003138 | 0.003140 |
| `C0` (`constant`) + LogitBias | **0.751452** | **0.857843** | 0.069547 | 1.0066 | 0.002567 | 0.002378 |
| **`C0` (`constant`) + Platt** | **0.751452** | **0.857843** | **0.069252** | **1.0066** | **0.000326** | **0.000343** |
| `C0` (`constant`) + Isotonic | 0.750975 | 0.857711 | 0.069267 | 1.0064 | 0.000245 | 0.000139 |

### 3. One-Shot Frozen Test (`test.parquet`, 4.06M clicks, Day 20 = T+2 without Day-19 refit)

| Model (`s2026`, trained through Day 18) | Test GAUC | Test AUC | Raw LogLoss → **Platt LogLoss** | Raw PCOC → **Platt PCOC** | Raw QECE → **Platt QECE** |
| --- | ---: | ---: | :---: | :---: | :---: |
| `BASE` | **0.733917** | **0.839486** | `0.072822` → **`0.072813`** | `1.0219` → **`0.9838`** | `0.000614` → **`0.000390` (−36.5%)** |
| `MoAE_CAT16` | 0.731540 | 0.839069 | `0.074278` → **`0.073011`** | `0.7595` → **`0.9437`** | `0.004199` → **`0.001755` (−58.2%)** |
| `GatedMoAE_sg` | 0.725887 | 0.834977 | `0.075734` → **`0.073439`** | `0.6582` → **`0.9540`** | `0.005919` → **`0.001922` (−67.5%)** |

---

## Visual Analysis (`train-19` Phase 4A)

| Calibration Reliability & QECE | Slice Uplift (`user_clicks`, `history`, `ad_freq`) | `GatedMoAE_sg` Layer × View Gates |
| :---: | :---: | :---: |
| ![Calibration](reports/figures/phase4_calibration.png) | ![Slices](reports/figures/phase4_slices.png) | ![Gates](reports/figures/phase4_gates.png) |

---

## Repository Structure

```text
ali_mac/
├── configs/                 # Evaluation protocol, local smoke, slice_7d & full-21d cloud configs
├── reports/                 # Phase 1, 2B, 3B, 3C, 4A, 4B markdown reports + figures/
│   └── figures/             # phase4_calibration.png, phase4_slices.png, phase4_gates.png
├── scripts/                 # Download, shard encoding, training, suites, calibration & Phase 4 analysis
├── src/
│   ├── data/                # Schema, streaming Parquet datasets, deterministic blake2b/crc32 encoder
│   ├── eval/                # Vectorized GAUC/AUC/LogLoss/PCOC/QECE, calibrators, Phase 4 slicing/plotting
│   ├── models/              # BASE, ShareBottom, MMoE, PLE, NATAL, MoAE, ImprovedMoAE, GatedMoAE
│   └── training/            # Multi-attribution & CAT9 losses, chronological 1-Epoch AMP trainer
└── tests/                   # 77 unit & integration tests (Phase 0 through Phase 4)
```

---

## Quick Start & Reproduction

### 1. Environment & Tests
```bash
conda create -n mac_cvr python=3.10 pip -y
conda activate mac_cvr
python -m pip install -r requirements.txt
pytest -q   # 77 passed
```

### 2. Local Smoke (`train-19` + `test` + vocabs, ~7.4 GB)
```bash
python scripts/download_data.py --preset local_dev
python scripts/smoke_test_phase0.py
python scripts/smoke_test_phase2.py
python scripts/smoke_test_phase3.py
```

### 3. Cloud `slice_7d` Training (`train-12..18` → `train-19`)
```bash
# Download & encode train-12..19 with large_hash (4.80M buckets)
python scripts/prepare_slice7d_colab.py --config configs/phase3_slice7d_colab.yaml --cleanup-raw

# Train MoAE_CAT16 or GatedMoAE_sg (constant LR + validation prediction export)
python scripts/train.py --config configs/phase3_slice7d_colab.yaml \
  --model MoAE --main-view last --aux-views first mta linear cartesian \
  --lr 0.004 --lamda 0.3 --lr-schedule constant --seed 2026 \
  --save-val-preds --save-ckpt --run-name MoAE_CAT16_s2026

python scripts/train.py --config configs/phase3_slice7d_colab.yaml \
  --model GatedMoAE --main-view last --aux-views first mta linear cartesian9 \
  --use-gated-fusion --stop-grad-aux --lr 0.004 --lamda 0.3 \
  --lr-schedule constant --seed 2026 --save-val-preds --save-ckpt --run-name GatedMoAE_sg_s2026
```

### 4. Phase 4 Validation Analysis & One-Shot Frozen Test
```bash
# Phase 4A: calibration, slice analysis, gate interpretability & figures on train-19
python scripts/analyze_phase4_val.py \
  --val-shard data/encoded/slice_7d/train-19.parquet \
  --base-ckpt <BASE_CKPT> --moae-ckpt <MOAE_CKPT> --gated-ckpt <GATED_CKPT>

# Phase 4B: locked one-shot evaluation on frozen test.parquet (strictly requires --confirm-frozen-test)
python scripts/prepare_encoded_shards.py --config configs/phase3_slice7d_colab.yaml \
  --input-files data/test/test.parquet --output-dir data/encoded/slice_7d/frozen --workers 4
python scripts/eval_frozen_test_phase4.py \
  --test-shard data/encoded/slice_7d/frozen/test.parquet --confirm-frozen-test \
  --platt-params results/phase4_val/platt_params.json \
  --base-ckpt <BASE_CKPT> --moae-ckpt <MOAE_CKPT> --gated-ckpt <GATED_CKPT>
```
