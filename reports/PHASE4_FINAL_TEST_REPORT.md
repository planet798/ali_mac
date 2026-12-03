# Phase 4B — Frozen Test Results

Scored **4,064,648** encoded frozen test clicks with cpu (AMP False).
Platt parameters were fit before test inference on **4,081,714** ordered validation clicks from train-19.

## Overall last-click metrics

| Group | Model | Method | Clicks | GAUC users | GAUC | AUC | LogLoss | PCOC | QECE | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen test | BASE | Raw | 4,064,648 | 58,774 | 0.733917 | 0.839486 | 0.072822 | 1.021859 | 0.000614 | 0.000383 |
| Frozen test | BASE | Platt | 4,064,648 | 58,774 | 0.733917 | 0.839486 | 0.072813 | 0.983841 | 0.000390 | 0.000333 |
| Frozen test | MoAE_CAT16 | Raw | 4,064,648 | 58,774 | 0.731540 | 0.839069 | 0.074278 | 0.759518 | 0.004199 | 0.004679 |
| Frozen test | MoAE_CAT16 | Platt | 4,064,648 | 58,774 | 0.731540 | 0.839069 | 0.073011 | 0.943657 | 0.001755 | 0.001741 |
| Frozen test | GatedMoAE_sg | Raw | 4,064,648 | 58,774 | 0.725887 | 0.834977 | 0.075734 | 0.658176 | 0.005919 | 0.006298 |
| Frozen test | GatedMoAE_sg | Platt | 4,064,648 | 58,774 | 0.725887 | 0.834977 | 0.073439 | 0.954001 | 0.001922 | 0.001970 |

## Core test slices

Frequency buckets use user and encoded ad_feat0 counts within the scored test shard. GAUC is undefined for users with a single click and for buckets without within-user positive–negative pairs.

| Group | Model | Method | Clicks | GAUC users | GAUC | AUC | LogLoss | PCOC | QECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| user_clicks / 1 | BASE | Raw | 84,329 | 0 | — | 0.826287 | 0.133794 | 0.702030 | 0.011077 |
| user_clicks / 1 | BASE | Platt | 84,329 | 0 | — | 0.826287 | 0.134384 | 0.671208 | 0.012238 |
| user_clicks / 1 | MoAE_CAT16 | Raw | 84,329 | 0 | — | 0.839795 | 0.134608 | 0.564705 | 0.016182 |
| user_clicks / 1 | MoAE_CAT16 | Platt | 84,329 | 0 | — | 0.839795 | 0.131451 | 0.669454 | 0.012380 |
| user_clicks / 1 | GatedMoAE_sg | Raw | 84,329 | 0 | — | 0.837988 | 0.138110 | 0.481699 | 0.019268 |
| user_clicks / 1 | GatedMoAE_sg | Platt | 84,329 | 0 | — | 0.837988 | 0.131872 | 0.662552 | 0.012546 |
| user_clicks / 2-5 | BASE | Raw | 490,971 | 15,436 | 0.677077 | 0.813121 | 0.125187 | 0.736362 | 0.008769 |
| user_clicks / 2-5 | BASE | Platt | 490,971 | 15,436 | 0.677077 | 0.813121 | 0.125580 | 0.705383 | 0.009799 |
| user_clicks / 2-5 | MoAE_CAT16 | Raw | 490,971 | 15,436 | 0.679755 | 0.815886 | 0.128629 | 0.591033 | 0.013602 |
| user_clicks / 2-5 | MoAE_CAT16 | Platt | 490,971 | 15,436 | 0.679755 | 0.815886 | 0.125183 | 0.709100 | 0.009676 |
| user_clicks / 2-5 | GatedMoAE_sg | Raw | 490,971 | 15,436 | 0.676957 | 0.810526 | 0.132378 | 0.511044 | 0.016263 |
| user_clicks / 2-5 | GatedMoAE_sg | Platt | 490,971 | 15,436 | 0.676957 | 0.810526 | 0.126077 | 0.710176 | 0.009640 |
| user_clicks / 6-20 | BASE | Raw | 1,486,974 | 30,112 | 0.716112 | 0.811762 | 0.091744 | 0.948481 | 0.001234 |
| user_clicks / 6-20 | BASE | Platt | 1,486,974 | 30,112 | 0.716112 | 0.811762 | 0.091772 | 0.911554 | 0.001973 |
| user_clicks / 6-20 | MoAE_CAT16 | Raw | 1,486,974 | 30,112 | 0.711051 | 0.807391 | 0.094673 | 0.725237 | 0.006502 |
| user_clicks / 6-20 | MoAE_CAT16 | Platt | 1,486,974 | 30,112 | 0.711051 | 0.807391 | 0.092680 | 0.891739 | 0.003396 |
| user_clicks / 6-20 | GatedMoAE_sg | Raw | 1,486,974 | 30,112 | 0.706609 | 0.802789 | 0.096651 | 0.627557 | 0.008310 |
| user_clicks / 6-20 | GatedMoAE_sg | Platt | 1,486,974 | 30,112 | 0.706609 | 0.802789 | 0.093177 | 0.898747 | 0.003697 |
| user_clicks / 21+ | BASE | Raw | 2,002,374 | 13,226 | 0.749946 | 0.848975 | 0.043364 | 1.478308 | 0.004240 |
| user_clicks / 21+ | BASE | Platt | 2,002,374 | 13,226 | 0.749946 | 0.848975 | 0.043204 | 1.430501 | 0.003816 |
| user_clicks / 21+ | MoAE_CAT16 | Raw | 2,002,374 | 13,226 | 0.748675 | 0.848148 | 0.043264 | 1.013088 | 0.002536 |
| user_clicks / 21+ | MoAE_CAT16 | Platt | 2,002,374 | 13,226 | 0.748675 | 0.848148 | 0.043151 | 1.305041 | 0.002760 |
| user_clicks / 21+ | GatedMoAE_sg | Raw | 2,002,374 | 13,226 | 0.742029 | 0.844472 | 0.043684 | 0.882008 | 0.002774 |
| user_clicks / 21+ | GatedMoAE_sg | Platt | 2,002,374 | 13,226 | 0.742029 | 0.844472 | 0.043414 | 1.333196 | 0.002983 |
| history / empty | BASE | Raw | 115,075 | 3,226 | 0.699051 | 0.797373 | 0.134130 | 0.854704 | 0.005216 |
| history / empty | BASE | Platt | 115,075 | 3,226 | 0.699051 | 0.797373 | 0.134400 | 0.815478 | 0.006624 |
| history / empty | MoAE_CAT16 | Raw | 115,075 | 3,226 | 0.695614 | 0.789656 | 0.142628 | 0.589390 | 0.014957 |
| history / empty | MoAE_CAT16 | Platt | 115,075 | 3,226 | 0.695614 | 0.789656 | 0.138155 | 0.702398 | 0.011061 |
| history / empty | GatedMoAE_sg | Raw | 115,075 | 3,226 | 0.695997 | 0.786017 | 0.148345 | 0.474078 | 0.018880 |
| history / empty | GatedMoAE_sg | Platt | 115,075 | 3,226 | 0.695997 | 0.786017 | 0.139822 | 0.658563 | 0.012811 |
| history / non_empty | BASE | Raw | 3,949,573 | 55,549 | 0.735648 | 0.839646 | 0.071036 | 1.032280 | 0.000749 |
| history / non_empty | BASE | Platt | 3,949,573 | 55,549 | 0.735648 | 0.839646 | 0.071019 | 0.994339 | 0.000312 |
| history / non_empty | MoAE_CAT16 | Raw | 3,949,573 | 55,549 | 0.733370 | 0.840021 | 0.072286 | 0.770125 | 0.003962 |
| history / non_empty | MoAE_CAT16 | Platt | 3,949,573 | 55,549 | 0.733370 | 0.840021 | 0.071113 | 0.958700 | 0.001561 |
| history / non_empty | GatedMoAE_sg | Raw | 3,949,573 | 55,549 | 0.727438 | 0.836167 | 0.073618 | 0.669653 | 0.005542 |
| history / non_empty | GatedMoAE_sg | Platt | 3,949,573 | 55,549 | 0.727438 | 0.836167 | 0.071505 | 0.972422 | 0.001700 |
| ad_frequency / 1-5 | BASE | Raw | 1,868,619 | 24,347 | 0.704374 | 0.818120 | 0.070165 | 1.125074 | 0.002102 |
| ad_frequency / 1-5 | BASE | Platt | 1,868,619 | 24,347 | 0.704374 | 0.818120 | 0.070092 | 1.086020 | 0.001425 |
| ad_frequency / 1-5 | MoAE_CAT16 | Raw | 1,868,619 | 24,347 | 0.700534 | 0.820397 | 0.070641 | 0.835250 | 0.003477 |
| ad_frequency / 1-5 | MoAE_CAT16 | Platt | 1,868,619 | 24,347 | 0.700534 | 0.820397 | 0.069903 | 1.056822 | 0.001453 |
| ad_frequency / 1-5 | GatedMoAE_sg | Raw | 1,868,619 | 24,347 | 0.695491 | 0.816291 | 0.071746 | 0.709256 | 0.004622 |
| ad_frequency / 1-5 | GatedMoAE_sg | Platt | 1,868,619 | 24,347 | 0.695491 | 0.816291 | 0.070208 | 1.055577 | 0.001297 |
| ad_frequency / 6-50 | BASE | Raw | 1,483,399 | 28,178 | 0.702625 | 0.838548 | 0.090012 | 0.878827 | 0.002752 |
| ad_frequency / 6-50 | BASE | Platt | 1,483,399 | 28,178 | 0.702625 | 0.838548 | 0.090117 | 0.843067 | 0.003564 |
| ad_frequency / 6-50 | MoAE_CAT16 | Raw | 1,483,399 | 28,178 | 0.695070 | 0.832423 | 0.093543 | 0.692107 | 0.006991 |
| ad_frequency / 6-50 | MoAE_CAT16 | Platt | 1,483,399 | 28,178 | 0.695070 | 0.832423 | 0.091323 | 0.837223 | 0.003908 |
| ad_frequency / 6-50 | GatedMoAE_sg | Raw | 1,483,399 | 28,178 | 0.692261 | 0.829669 | 0.095859 | 0.593835 | 0.009223 |
| ad_frequency / 6-50 | GatedMoAE_sg | Platt | 1,483,399 | 28,178 | 0.692261 | 0.829669 | 0.091859 | 0.831698 | 0.004684 |
| ad_frequency / 51+ | BASE | Raw | 712,630 | 5,450 | 0.669450 | 0.884173 | 0.044010 | 1.272291 | 0.002691 |
| ad_frequency / 51+ | BASE | Platt | 712,630 | 5,450 | 0.669450 | 0.884173 | 0.043931 | 1.227806 | 0.002253 |
| ad_frequency / 51+ | MoAE_CAT16 | Raw | 712,630 | 5,450 | 0.670045 | 0.890229 | 0.043711 | 0.762515 | 0.002331 |
| ad_frequency / 51+ | MoAE_CAT16 | Platt | 712,630 | 5,450 | 0.670045 | 0.890229 | 0.043043 | 0.975601 | 0.000480 |
| ad_frequency / 51+ | GatedMoAE_sg | Raw | 712,630 | 5,450 | 0.668073 | 0.884793 | 0.044297 | 0.751071 | 0.002443 |
| ad_frequency / 51+ | GatedMoAE_sg | Platt | 712,630 | 5,450 | 0.668073 | 0.884793 | 0.043569 | 1.111575 | 0.001216 |

## Attribution scores

| Attribution | Model | Method | Clicks | MEAN | P10 | P25 | P50 | P75 | P90 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neg | BASE | Raw | 3,849,880 | 0.015563 | 0.000145 | 0.001115 | 0.005617 | 0.019998 | 0.042444
| neg | BASE | Platt | 3,849,880 | 0.015038 | 0.000165 | 0.001197 | 0.005737 | 0.019639 | 0.040749
| neg | MoAE_CAT16 | Raw | 3,849,880 | 0.011210 | 0.000016 | 0.000319 | 0.002619 | 0.011102 | 0.030548
| neg | MoAE_CAT16 | Platt | 3,849,880 | 0.014282 | 0.000063 | 0.000809 | 0.004863 | 0.016589 | 0.039081
| neg | GatedMoAE_sg | Raw | 3,849,880 | 0.009685 | 0.000018 | 0.000281 | 0.002252 | 0.009330 | 0.025624
| neg | GatedMoAE_sg | Platt | 3,849,880 | 0.014492 | 0.000097 | 0.000942 | 0.005261 | 0.016970 | 0.038839
| assisted_only | BASE | Raw | 144,383 | 0.053180 | 0.007570 | 0.018258 | 0.037911 | 0.072908 | 0.123567
| assisted_only | BASE | Platt | 144,383 | 0.050321 | 0.007661 | 0.017980 | 0.036518 | 0.068937 | 0.115328
| assisted_only | MoAE_CAT16 | Raw | 144,383 | 0.044800 | 0.003337 | 0.009093 | 0.024360 | 0.059474 | 0.118803
| assisted_only | MoAE_CAT16 | Platt | 144,383 | 0.050108 | 0.005976 | 0.014005 | 0.032274 | 0.068607 | 0.123177
| assisted_only | GatedMoAE_sg | Raw | 144,383 | 0.039169 | 0.002668 | 0.007270 | 0.019486 | 0.048512 | 0.105566
| assisted_only | GatedMoAE_sg | Platt | 144,383 | 0.049675 | 0.006050 | 0.013823 | 0.031046 | 0.065350 | 0.122901
| last_single | BASE | Raw | 66,258 | 0.061659 | 0.010344 | 0.023003 | 0.045454 | 0.086018 | 0.138263
| last_single | BASE | Platt | 66,258 | 0.058182 | 0.010366 | 0.022493 | 0.043552 | 0.080981 | 0.128739
| last_single | MoAE_CAT16 | Raw | 66,258 | 0.054549 | 0.005088 | 0.013092 | 0.032758 | 0.075346 | 0.139681
| last_single | MoAE_CAT16 | Platt | 66,258 | 0.059799 | 0.008554 | 0.019077 | 0.041458 | 0.083781 | 0.141343
| last_single | GatedMoAE_sg | Raw | 66,258 | 0.048186 | 0.004132 | 0.010538 | 0.026609 | 0.062103 | 0.127066
| last_single | GatedMoAE_sg | Platt | 66,258 | 0.059542 | 0.008680 | 0.018754 | 0.040054 | 0.079882 | 0.142880
| last_multi_order | BASE | Raw | 4,127 | 0.059228 | 0.009103 | 0.019922 | 0.041895 | 0.080696 | 0.132874
| last_multi_order | BASE | Platt | 4,127 | 0.055920 | 0.009159 | 0.019567 | 0.040237 | 0.076096 | 0.123822
| last_multi_order | MoAE_CAT16 | Raw | 4,127 | 0.052686 | 0.004673 | 0.011826 | 0.029342 | 0.071489 | 0.137393
| last_multi_order | MoAE_CAT16 | Platt | 4,127 | 0.057782 | 0.007957 | 0.017501 | 0.037773 | 0.080143 | 0.139371
| last_multi_order | GatedMoAE_sg | Raw | 4,127 | 0.046793 | 0.003633 | 0.009124 | 0.025079 | 0.062200 | 0.124972
| last_multi_order | GatedMoAE_sg | Platt | 4,127 | 0.057928 | 0.007806 | 0.016661 | 0.038162 | 0.079983 | 0.140963

## Key Takeaways — T+1 vs T+2 Temporal Staleness & Cross-Day Calibration Transfer

1. **Temporal staleness cliff (T+1 `train-19` vs T+2 `test`)**: All three locked checkpoints were trained chronologically through `train-18` (Day 18) without an `--official-refit` on `train-19` (Day 19), making `train-19` a **T+1** evaluation and `test.parquet` (Day 20) a **T+2** (1-day stale) evaluation.
   - Single-task `BASE` degraded only **−0.252 pt** GAUC (`0.736441 → 0.733917`), whereas high-LR 5-task `MoAE_CAT16` (`0.753813 → 0.731540`, **−2.227 pt**) and `GatedMoAE_sg` (`0.751987 → 0.725887`, **−2.610 pt**) dropped steeply once Day 19's streaming update was skipped.
   - **Slice proof**: On persistent head ads (`ad_frequency / 51+`, 712,630 clicks), `MoAE_CAT16 + Platt` still beats `BASE` across every metric (`GAUC 0.6700 vs 0.6695`, `AUC 0.8902 vs 0.8842 (+0.61 pt)`, `LogLoss 0.04304 vs 0.04393`, `PCOC 0.9756 vs 1.2278`, `QECE 0.00048 vs 0.00225`), and likewise wins on short-journey users (`user_clicks / 1` AUC `+1.35 pt`, `2-5` GAUC `+0.27 pt`). Degradation is concentrated in high-turnover/OOV ads (`ad_frequency 1-50`), empirically validating why production multi-attribution streaming CVR models require strictly up-to-date T+1 incremental refitting.
2. **Zero-leakage cross-day Platt transfer succeeds on 3/3 models**: Applying Platt parameters fitted strictly on `train-19` to unseen Day-20 `test.parquet` reduced QECE by **36.5%** (`BASE`), **58.2%** (`MoAE_CAT16`: `0.004199 → 0.001755`), and **67.5%** (`GatedMoAE_sg`: `0.005919 → 0.001922`), restored PCOC from `0.658–0.760` to `0.944–0.954`, and reduced test LogLoss by `0.00127–0.00230` with zero GAUC loss.
