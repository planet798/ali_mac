# Phase 1 EDA

Validation `data/train/train-19.parquet` contains 4,081,714 clicks. Frozen test `data/test/test.parquet` contains 4,064,648 clicks.

All feature selection, threshold tuning and hyperparameter tuning use validation exclusively. Phase 1 uses frozen test only for aggregate integrity and distribution-drift checks. [Frozen evaluation protocol](../configs/eval_protocol.yaml)

Runtime was 656.989 seconds and peak RSS was 2291.50 MiB using Arrow batches of at most 65,536 rows. [Machine-readable stats](../results/eda_phase1_stats.json)

## 1. Vocab ID audit

16 of 16 feature vocabs map `f0661c2a7c52` to ID 0. User ID 0 maps to `f0661c2a7c52`. User ID 0 is the shared sentinel. It appears on 19 validation clicks and 0 frozen test clicks. Those clicks are grouped by the raw token in user statistics.

| Vocab | Entries | Max ID | ID 0 token | ID 1 token | `f0661c2a7c52` ID |
| --- | --- | --- | --- | --- | --- |
| `ad_feat0` | 15,070,210 | 15,070,209 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `ad_feat1` | 17,842 | 17,841 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `ad_feat2` | 1,793,236 | 1,793,235 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `ad_feat3` | 587 | 586 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `ad_feat4` | 139 | 138 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `ad_feat5` | 4 | 3 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `context_feat0` | 15,947,939 | 15,947,938 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `context_feat1` | 39 | 38 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `context_feat2` | 650 | 649 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `context_feat3` | 2,380 | 2,379 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_feat0` | 101 | 100 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_feat1` | 7 | 6 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_feat2` | 4 | 3 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_feat3` | 11 | 10 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_feat4` | 3 | 2 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_feat5` | 10 | 9 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |
| `user_id` | 823,350 | 823,349 | `f0661c2a7c52` | `3ca96e7e9374` | 0 |

## 2. Attribution labels and weights

Positives use `weight > 0`. Numeric nulls, NaNs and infinities are counted separately. Weight quantiles and the MML difference use finite values.

| Day | Target | Rows | Positives | Positive rate | Negative weights | None | NaN | Inf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | last | 4,081,714 | 69,152 | 1.69419023% | 0 | 0 | 0 | 0 |
| Validation | first | 4,081,714 | 75,728 | 1.85529902% | 0 | 0 | 0 | 0 |
| Validation | mta | 4,081,714 | 189,005 | 4.63053021% | 0 | 0 | 0 | 0 |
| Validation | linear | 4,081,714 | 224,005 | 5.48801312% | 0 | 0 | 0 | 0 |
| Frozen test | last | 4,064,648 | 70,385 | 1.73163826% | 0 | 0 | 0 | 0 |
| Frozen test | first | 4,064,648 | 70,718 | 1.73983085% | 0 | 0 | 0 | 0 |
| Frozen test | mta | 4,064,648 | 185,161 | 4.55540062% | 0 | 0 | 0 | 0 |
| Frozen test | linear | 4,064,648 | 214,768 | 5.28380317% | 0 | 0 | 0 | 0 |

| Target | Frozen test − validation (percentage points) |
| --- | --- |
| last | +0.03744803 |
| first | -0.11546817 |
| mta | -0.07512960 |
| linear | -0.20420995 |

### Validation positive weights

| Target | min | p10 | p25 | p50 | p75 | p90 | p99 | max | mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| last | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 37 | 1.0771633503 |
| first | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 24 | 1.0935981407 |
| mta | 1e-06 | 0.0702334 | 0.155925 | 0.301197 | 0.554315 | 1 | 1.83622672 | 18.5 | 0.41860122862 |
| linear | 0.033333 | 0.090909 | 0.142857 | 0.25 | 0.5 | 1 | 1.333333 | 18.5 | 0.35155898122 |

| Target | 0 < w < 1 | w = 1 | w > 1 | w > 1 among positives |
| --- | --- | --- | --- | --- |
| last | 0 | 65,061 | 4,091 | 5.91595326% |
| first | 0 | 70,291 | 5,437 | 7.17964293% |
| mta | 160,334 | 25,024 | 3,647 | 1.92957858% |
| linear | 197,991 | 23,420 | 2,594 | 1.15800987% |

### Conditional overlap P(column positive given row positive)

| Row / column | last | first | mta | linear |
| --- | --- | --- | --- | --- |
| last | 100.00000000% | 34.72639981% | 94.78829246% | 100.00000000% |
| first | 31.71085992% | 100.00000000% | 86.95594760% | 100.00000000% |
| mta | 34.68056401% | 34.84034814% | 100.00000000% | 100.00000000% |
| linear | 30.87073949% | 33.80638825% | 84.37534876% | 100.00000000% |

### Jaccard similarity

| Row / column | last | first | mta | linear |
| --- | --- | --- | --- | --- |
| last | 100.00000000% | 19.86828388% | 34.03163923% | 30.87073949% |
| first | 19.86828388% | 100.00000000% | 33.10991890% | 33.80638825% |
| mta | 34.03163923% | 33.10991890% | 100.00000000% | 84.37534876% |
| linear | 30.87073949% | 33.80638825% | 84.37534876% | 100.00000000% |

### CAT class distribution

PyMAL bit order from low to high is `last`, `first`, `linear`, `mta`, verified in `reference/PyMAL/utils/utils.py:55` in the local checkout.

| Class | Clicks | Share | Frequency |
| --- | --- | --- | --- |
| 0 | 3,857,709 | 94.51198688% |  |
| 1 | 0 | 0.00000000% | **Empty** |
| 2 | 0 | 0.00000000% | **Empty** |
| 3 | 0 | 0.00000000% | **Empty** |
| 4 | 21,545 | 0.52784198% |  |
| 5 | 3,577 | 0.08763475% |  |
| 6 | 9,851 | 0.24134469% |  |
| 7 | 27 | 0.00066149% | **< 0.01%** |
| 8 | 0 | 0.00000000% | **Empty** |
| 9 | 0 | 0.00000000% | **Empty** |
| 10 | 0 | 0.00000000% | **Empty** |
| 11 | 0 | 0.00000000% | **Empty** |
| 12 | 81,594 | 1.99901316% |  |
| 13 | 41,561 | 1.01822421% |  |
| 14 | 41,863 | 1.02562306% |  |
| 15 | 23,987 | 0.58766979% |  |

### MML on validation

Mean `mta - linear` on positive clicks, with the comparison values from [MAC Appendix B](https://arxiv.org/html/2603.02184v2#A2).

| Positive target | Clicks with finite difference | Validation mean | Paper mean |
| --- | --- | --- | --- |
| last | 69,152 | 0.053569731837 | +0.05 |
| first | 75,728 | -0.026640711401 | -0.03 |

## 3. User activity, GAUC coverage and conversion paths

| Day | Unique users | Null user-ID clicks | min | p50 | p75 | p90 | p95 | p99 | max | mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 429,654 | 0 | 1 | 5 | 11 | 22 | 34 | 73 | 1035 | 9.5000023275 |
| Frozen test | 425,384 | 0 | 1 | 5 | 11 | 22 | 34 | 73 | 17399 | 9.5552442029 |

GAUC eligibility requires at least one positive click and one nonpositive click for the same target and user in the day. Covered clicks include every click from eligible users. Frozen test coverage is an aggregate eligibility check.

| Day | Target | Valid users | Share of users | Covered clicks | Share of clicks |
| --- | --- | --- | --- | --- | --- |
| Validation | last | 58,952 | 13.72080791% | 917,171 | 22.47024167% |
| Validation | first | 63,671 | 14.81913354% | 996,175 | 24.40580109% |
| Validation | mta | 80,217 | 18.67013923% | 1,326,554 | 32.49992528% |
| Validation | linear | 85,280 | 19.84852928% | 1,405,807 | 34.44158508% |
| Frozen test | last | 58,774 | 13.81669268% | 963,794 | 23.71162275% |
| Frozen test | first | 57,498 | 13.51672841% | 953,513 | 23.45868572% |
| Frozen test | mta | 76,033 | 17.87396799% | 1,314,173 | 32.33177879% |
| Frozen test | linear | 79,481 | 18.68452974% | 1,372,763 | 33.77323202% |

### Validation conversion path complexity

Users with at least one `last` positive are grouped by `linear_pos_cnt / last_pos_cnt`. Clicks are all validation clicks from users in each bucket. A ratio of 1 is the single-click conversion proxy. The additional bucket checks whether any users fall below 1. [MAC §6.2.2](https://arxiv.org/html/2603.02184v2#S6.SS2.SSS2)

| Path ratio | Users | Clicks |
| --- | --- | --- |
| [1.0, 1.0] | 23,996 | 236,037 |
| (1.0, 2.0] | 13,222 | 190,818 |
| (2.0, 4.0] | 18,075 | 311,503 |
| (4.0, +inf) | 6,887 | 182,236 |
| < 1.0 | 0 | 0 |

## 4. Sequence padding and multimodal integrity

Lengths are counts of list rows and `None` counts null elements inside lists.

| Day | Column | Length distribution | Slots | None elements |
| --- | --- | --- | --- | --- |
| Validation | `ad_feat0_seq` | 20 = 4,081,714 | 81,634,280 | 0 |
| Validation | `ad_feat1_seq` | 20 = 4,081,714 | 81,634,280 | 0 |
| Validation | `ad_feat2_seq` | 20 = 4,081,714 | 81,634,280 | 0 |
| Validation | `mm_feat0_seq` | 20 = 4,081,714 | 81,634,280 | 0 |
| Validation | `mm_feat1_seq` | 20 = 4,081,714 | 81,634,280 | 0 |
| Frozen test | `ad_feat0_seq` | 20 = 4,064,648 | 81,292,960 | 0 |
| Frozen test | `ad_feat1_seq` | 20 = 4,064,648 | 81,292,960 | 0 |
| Frozen test | `ad_feat2_seq` | 20 = 4,064,648 | 81,292,960 | 0 |
| Frozen test | `mm_feat0_seq` | 20 = 4,064,648 | 81,292,960 | 0 |
| Frozen test | `mm_feat1_seq` | 20 = 4,064,648 | 81,292,960 | 0 |

### Validation top five sequence tokens

| Column | Rank | Token | Slots | Share of all slots in column |
| --- | --- | --- | --- | --- |
| `ad_feat0_seq` | 1 | `dbee74ee5fbf` | 2,449,260 | 3.00028370% |
| `ad_feat0_seq` | 2 | `73c9e815210e` | 299,074 | 0.36635835% |
| `ad_feat0_seq` | 3 | `8c967a0e4655` | 279,437 | 0.34230350% |
| `ad_feat0_seq` | 4 | `31225f74b5e8` | 72,329 | 0.08860126% |
| `ad_feat0_seq` | 5 | `59f5377d6eae` | 68,243 | 0.08359601% |
| `ad_feat1_seq` | 1 | `dbee74ee5fbf` | 2,449,260 | 3.00028370% |
| `ad_feat1_seq` | 2 | `7534bd3e9863` | 1,128,889 | 1.38286146% |
| `ad_feat1_seq` | 3 | `71245b40d70c` | 1,078,765 | 1.32146079% |
| `ad_feat1_seq` | 4 | `dc0b1c5767be` | 692,379 | 0.84814737% |
| `ad_feat1_seq` | 5 | `c84ce52c8708` | 641,228 | 0.78548865% |
| `ad_feat2_seq` | 1 | `2a226a70ddb6` | 2,917,182 | 3.57347673% |
| `ad_feat2_seq` | 2 | `dbee74ee5fbf` | 2,449,260 | 3.00028370% |
| `ad_feat2_seq` | 3 | `917ec32fdf9f` | 1,736,865 | 2.12761722% |
| `ad_feat2_seq` | 4 | `f950e45446f2` | 1,610,006 | 1.97221804% |
| `ad_feat2_seq` | 5 | `b77844877820` | 1,161,693 | 1.42304556% |

All three sequence columns contain 20 copies of the vocab ID 0 token `f0661c2a7c52` on 0 validation rows (0.00000000%).

| Validation column | Rows with 20 identical non-null tokens | Share of rows |
| --- | --- | --- |
| `ad_feat0_seq` | 122,704 | 3.00618809% |
| `ad_feat1_seq` | 125,024 | 3.06302695% |
| `ad_feat2_seq` | 126,218 | 3.09227937% |

### Candidate `f0661c2a7c52` (vocab ID 0 token)

19 validation slots contain this token. It occurs on 19 rows (0.00046549%), including 0 full length-20 rows (0.00000000%). Head, tail and scattered counts below cover partially filled rows.

| Head only | Tail only | Scattered |
| --- | --- | --- |
| 0 | 0 | 19 |

| Zero-based position | Occurrences | Available slots | Rate |
| --- | --- | --- | --- |
| 0 | 0 | 4,081,714 | 0.00000000% |
| 1 | 0 | 4,081,714 | 0.00000000% |
| 2 | 0 | 4,081,714 | 0.00000000% |
| 3 | 0 | 4,081,714 | 0.00000000% |
| 4 | 0 | 4,081,714 | 0.00000000% |
| 5 | 0 | 4,081,714 | 0.00000000% |
| 6 | 0 | 4,081,714 | 0.00000000% |
| 7 | 0 | 4,081,714 | 0.00000000% |
| 8 | 0 | 4,081,714 | 0.00000000% |
| 9 | 0 | 4,081,714 | 0.00000000% |
| 10 | 19 | 4,081,714 | 0.00046549% |
| 11 | 0 | 4,081,714 | 0.00000000% |
| 12 | 0 | 4,081,714 | 0.00000000% |
| 13 | 0 | 4,081,714 | 0.00000000% |
| 14 | 0 | 4,081,714 | 0.00000000% |
| 15 | 0 | 4,081,714 | 0.00000000% |
| 16 | 0 | 4,081,714 | 0.00000000% |
| 17 | 0 | 4,081,714 | 0.00000000% |
| 18 | 0 | 4,081,714 | 0.00000000% |
| 19 | 0 | 4,081,714 | 0.00000000% |

| Other sequence | Slots at candidate positions | Same token at candidate | Same token elsewhere | Own top token at candidate | Own top token elsewhere |
| --- | --- | --- | --- | --- | --- |
| `ad_feat1_seq` | 19 | 0 | 451 | 0 | 2,449,260 |
| `ad_feat2_seq` | 19 | 0 | 0 | 0 | 2,917,182 |

Multimodal summaries use finite values at aligned row positions. If modes tie, the smallest value is reported.

| Column | Positions | Finite values | Min | Median | Mode | Mode count | Max | Unaligned slots |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mm_feat0_seq` | Candidate | 19 | -0.18358573317 | 0.061362080276 | 0.061362080276 | 2 | 0.19249589741 | 0 |
| `mm_feat0_seq` | Other aligned | 81,634,261 | -0.46270599961 | 0.043617002666 | 0 | 6,230,324 | 1 | 0 |
| `mm_feat1_seq` | Candidate | 19 | 0.043497975916 | 0.11314675957 | 0.10559780151 | 2 | 0.20610767603 | 0 |
| `mm_feat1_seq` | Other aligned | 81,634,261 | -0.35326576233 | 0.14649383724 | 0 | 7,137,644 | 1 | 0 |

### Candidate `dbee74ee5fbf` (ad_feat0_seq top token)

2,449,260 validation slots contain this token. It occurs on 122,463 rows (3.00028370%), including 122,463 full length-20 rows (3.00028370%). Head, tail and scattered counts below cover partially filled rows.

`dbee74ee5fbf` marks empty purchase histories in the observed data. Every occurrence fills the entire sequence, aligns across all three categorical columns and has zero in both multimodal columns.

| Head only | Tail only | Scattered |
| --- | --- | --- |
| 0 | 0 | 0 |

| Zero-based position | Occurrences | Available slots | Rate |
| --- | --- | --- | --- |
| 0 | 122,463 | 4,081,714 | 3.00028370% |
| 1 | 122,463 | 4,081,714 | 3.00028370% |
| 2 | 122,463 | 4,081,714 | 3.00028370% |
| 3 | 122,463 | 4,081,714 | 3.00028370% |
| 4 | 122,463 | 4,081,714 | 3.00028370% |
| 5 | 122,463 | 4,081,714 | 3.00028370% |
| 6 | 122,463 | 4,081,714 | 3.00028370% |
| 7 | 122,463 | 4,081,714 | 3.00028370% |
| 8 | 122,463 | 4,081,714 | 3.00028370% |
| 9 | 122,463 | 4,081,714 | 3.00028370% |
| 10 | 122,463 | 4,081,714 | 3.00028370% |
| 11 | 122,463 | 4,081,714 | 3.00028370% |
| 12 | 122,463 | 4,081,714 | 3.00028370% |
| 13 | 122,463 | 4,081,714 | 3.00028370% |
| 14 | 122,463 | 4,081,714 | 3.00028370% |
| 15 | 122,463 | 4,081,714 | 3.00028370% |
| 16 | 122,463 | 4,081,714 | 3.00028370% |
| 17 | 122,463 | 4,081,714 | 3.00028370% |
| 18 | 122,463 | 4,081,714 | 3.00028370% |
| 19 | 122,463 | 4,081,714 | 3.00028370% |

| Other sequence | Slots at candidate positions | Same token at candidate | Same token elsewhere | Own top token at candidate | Own top token elsewhere |
| --- | --- | --- | --- | --- | --- |
| `ad_feat1_seq` | 2,449,260 | 2,449,260 | 0 | 2,449,260 | 0 |
| `ad_feat2_seq` | 2,449,260 | 2,449,260 | 0 | 0 | 2,917,182 |

Multimodal summaries use finite values at aligned row positions. If modes tie, the smallest value is reported.

| Column | Positions | Finite values | Min | Median | Mode | Mode count | Max | Unaligned slots |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mm_feat0_seq` | Candidate | 2,449,260 | 0 | 0 | 0 | 2,449,260 | 0 | 0 |
| `mm_feat0_seq` | Other aligned | 79,185,020 | -0.46270599961 | 0.048226414248 | 0 | 3,781,064 | 1 | 0 |
| `mm_feat1_seq` | Candidate | 2,449,260 | 0 | 0 | 0 | 2,449,260 | 0 | 0 |
| `mm_feat1_seq` | Other aligned | 79,185,020 | -0.35326576233 | 0.1510258168 | 0 | 4,688,384 | 1 | 0 |

### Multimodal value integrity

Numeric nulls and NaNs are disjoint. The outside-range count includes infinities. Validation quantiles use all finite values from the respective column.

| Day | Column | Slots | None | NaN | Inf | Outside [−1, 1] |
| --- | --- | --- | --- | --- | --- | --- |
| Validation | `mm_feat0_seq` | 81,634,280 | 0 | 0 | 0 | 0 |
| Validation | `mm_feat1_seq` | 81,634,280 | 0 | 0 | 0 | 0 |
| Frozen test | `mm_feat0_seq` | 81,292,960 | 0 | 0 | 0 | 0 |
| Frozen test | `mm_feat1_seq` | 81,292,960 | 0 | 0 | 0 | 0 |

| Validation column | min | p01 | p05 | p50 | p95 | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mm_feat0_seq` | -0.46270599961 | -0.17750948116 | -0.11192473806 | 0.043617015705 | 0.29225409031 | 0.4918509689 | 1 |
| `mm_feat1_seq` | -0.35326576233 | -0.065818764269 | -0.0012811237248 | 0.14649381489 | 0.45715156496 | 0.73141364336 | 1 |

## 5. Feature concentration and day-to-day drift

Validation click coverage is cumulative. When a column has fewer than K categories, top-K covers the entire column.

| Feature | Validation unique | Null clicks | Top 1 | Top 100 | Top 10,000 | Top 65,536 |
| --- | --- | --- | --- | --- | --- | --- |
| `ad_feat0` | 1,750,855 | 0 | 3.73436257% | 5.20644024% | 16.21823577% | 31.75908454% |
| `context_feat0` | 2,321,354 | 0 | 0.12673597% | 1.83094651% | 9.07719159% | 20.64039764% |
| `ad_feat2` | 426,114 | 0 | 3.79213242% | 14.28382782% | 51.54354274% | 77.60046392% |
| `ad_feat1` | 11,716 | 0 | 3.79213242% | 39.51389049% | 99.94367562% | 100.00000000% |

Overlap divides the exact intersection by distinct frozen test values. `ad_feat0` is the item key for this check.

| Key | Validation unique | Frozen test unique | Intersection | Share of frozen test unique |
| --- | --- | --- | --- | --- |
| `user_id` | 429,654 | 425,384 | 301,841 | 70.95729976% |
| `ad_feat0` | 1,750,855 | 1,503,933 | 742,831 | 49.39255938% |

Click OOV means the frozen test click's raw token did not occur on validation day. The denominator is all frozen test clicks for each key.

| Key | Unseen frozen test clicks | Click OOV rate |
| --- | --- | --- |
| `user_id` | 678,210 | 16.68557769% |
| `ad_feat0` | 1,355,647 | 33.35213775% |
| `context_feat0` | 2,021,635 | 49.73702520% |
| `ad_feat2` | 201,167 | 4.94918625% |
| `ad_feat1` | 1,591 | 0.03914238% |
