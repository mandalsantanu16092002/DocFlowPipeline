# DocFlow evaluation report

*LLM mode:* `mock` | *data:* `data_eval` (1500 cases: 464 dev / 1036 test) | *bootstrap:* 1000 case-level resamples, seed 0 | *production config:* **B v2**

> **Mock mode.** The "models" are simulated (deterministic parser + injected mistakes). These numbers validate the pipeline and the evaluation harness; they do **not** measure real-LLM quality. Re-run with `LLM_MODE=live` (then replay with `cached`) for real-model results.

All metrics are on the **test** split. Thresholds are chosen on **dev** and only *reported* on test. Metric intervals are percentile bootstrap 95% CIs resampling whole cases (fields inside a case are correlated); the approval-rate intervals in section 3 are exact binomial (Clopper-Pearson), because a bootstrap cannot express uncertainty when zero errors were observed.

## 1. Model x prompt comparison

| config | Classifier acc | Field F1 | Case verdict acc | ECE (fields) | ECE (cases) |
|---|---|---|---|---|---|
| A v1 | 0.962 [0.955, 0.968] | 0.951 [0.947, 0.955] | 0.551 [0.520, 0.580] | 0.093 [0.091, 0.094] | 0.144 [0.130, 0.168] |
| A v2 | 0.975 [0.970, 0.981] | 0.970 [0.967, 0.973] | 0.717 [0.690, 0.744] | 0.092 [0.091, 0.093] | 0.134 [0.120, 0.156] |
| B v1 | 0.982 [0.977, 0.987] | 0.976 [0.972, 0.978] | 0.732 [0.707, 0.757] | 0.092 [0.091, 0.093] | 0.145 [0.126, 0.163] |
| B v2 | 0.990 [0.987, 0.994] | 0.987 [0.984, 0.989] | 0.854 [0.829, 0.875] | 0.094 [0.093, 0.095] | 0.142 [0.139, 0.161] |

![configs](fig_configs.png)

**Paired bootstrap differences** (same resampled cases for both systems; *significant* = the 95% CI excludes 0):

| comparison | metric | diff | 95% CI | significant |
|---|---|---|---|---|
| Prompt v1 -> v2 (model A) | Classifier acc | +0.014 | [+0.005, +0.023] | yes |
| Prompt v1 -> v2 (model A) | Field F1 | +0.019 | [+0.014, +0.025] | yes |
| Prompt v1 -> v2 (model A) | Case verdict acc | +0.166 | [+0.129, +0.206] | yes |
| Prompt v1 -> v2 (model B) | Classifier acc | +0.009 | [+0.003, +0.015] | yes |
| Prompt v1 -> v2 (model B) | Field F1 | +0.011 | [+0.008, +0.015] | yes |
| Prompt v1 -> v2 (model B) | Case verdict acc | +0.123 | [+0.091, +0.155] | yes |
| Model A -> B (prompt v1) | Classifier acc | +0.020 | [+0.012, +0.029] | yes |
| Model A -> B (prompt v1) | Field F1 | +0.024 | [+0.019, +0.029] | yes |
| Model A -> B (prompt v1) | Case verdict acc | +0.181 | [+0.143, +0.224] | yes |
| Model A -> B (prompt v2) | Classifier acc | +0.015 | [+0.008, +0.022] | yes |
| Model A -> B (prompt v2) | Field F1 | +0.017 | [+0.013, +0.021] | yes |
| Model A -> B (prompt v2) | Case verdict acc | +0.137 | [+0.102, +0.170] | yes |

## 2. Calibration

ECE = sum over 10 equal-width confidence bins of (bin share) x |accuracy - mean confidence|. 0 = perfectly calibrated.

| confidence of | ECE [95% CI] |
|---|---|
| extractor fields | 0.094 [0.093, 0.095] |
| reasoner checks | 0.138 [0.134, 0.142] |
| reasoner case verdict | 0.142 [0.139, 0.161] |

![reliability](fig_reliability.png)

Extractor-field reliability bins (test):

| mean confidence | observed accuracy | n fields |
|---|---|---|
| 0.000 | 0.000 | 413 |
| 0.376 | 0.000 | 21 |
| 0.447 | 0.000 | 65 |
| 0.551 | 0.755 | 326 |
| 0.652 | 0.770 | 282 |
| 0.748 | 0.787 | 315 |
| 0.860 | 0.998 | 18713 |
| 0.945 | 1.000 | 21235 |

## 3. Auto-approve vs human-review threshold

A case is auto-approved only if the reasoner flagged **no exception** and its overall confidence is >= the threshold; everything else goes to the human review queue. A *false approval* is an auto-approved case that truly is a business exception.

**Chosen `min_confidence` = 0.67**: the lowest threshold whose exact 95% upper bound of the dev false-approval rate is <= 2.0% (dev: 159 approved, 0 false approvals, upper bound 1.9%).

Realised on the **held-out test split**:

| quantity | estimate [95% CI] |
|---|---|
| automation rate (auto-approved / all cases) | 32.6% [29.8%, 35.6%] |
| human-review workload | 67.4% (all-review baseline: 100%) |
| false-approval rate (false approvals / approved) | 1.2% [0.3%, 3.0%] |
| exception leakage (false approvals / all real exceptions) | 0.7% [0.2%, 1.7%] |

Counts: 338 auto-approved of 1036 test cases, 4 false approvals.

![thresholds](fig_thresholds.png)

## 4. Where the errors are (production config, test split)

| field | TP | FP | FN | F1 |
|---|---|---|---|---|
| `tax` | 1009 | 15 | 27 | 0.980 |
| `lines.*.amount` | 2482 | 34 | 68 | 0.980 |
| `invoice_number` | 1015 | 18 | 21 | 0.981 |
| `po_date` | 919 | 13 | 21 | 0.982 |
| `invoice_date` | 1014 | 15 | 22 | 0.982 |
| `vendor_id` | 921 | 11 | 19 | 0.984 |
| `po_number` | 2814 | 30 | 58 | 0.985 |
| `gr_number` | 922 | 10 | 18 | 0.985 |
| `lines.*.quantity` | 4760 | 45 | 98 | 0.985 |
| `lines.*.unit_price` | 4761 | 44 | 97 | 0.985 |
| `total` | 1942 | 19 | 34 | 0.987 |
| `receipt_date` | 924 | 8 | 16 | 0.987 |
| `lines.*.sku` | 7044 | 50 | 122 | 0.988 |
| `subtotal` | 1018 | 6 | 18 | 0.988 |
| `lines.*.quantity_received` | 2272 | 17 | 36 | 0.988 |
| `vendor_name` | 1959 | 6 | 17 | 0.994 |
| `lines.*.description` | 4805 | 0 | 53 | 0.995 |

| documents | TP | FP | FN | F1 |
|---|---|---|---|---|
| clean (OCR noise) | 32941 | 296 | 603 | 0.987 |
| noisy (OCR noise) | 7640 | 45 | 142 | 0.988 |

| injected fault | cases | reasoner verdict accuracy | false approvals |
|---|---|---|---|
| wrong_amount | 145 | 0.841 | 2 |
| missing_po | 96 | 0.958 | 1 |
| duplicate_invoice | 153 | 0.843 | 0 |
| vendor_mismatch | 146 | 0.863 | 0 |
| quantity_mismatch | 154 | 0.896 | 1 |
| ocr_noise | 262 | 0.870 | 1 |
| (none) | 324 | 0.818 | 0 |

Every wrong field is listed in `field_errors.jsonl` - the input to the error-analysis loop.
