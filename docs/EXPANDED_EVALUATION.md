# Expanded JAAD evaluation

## What changed

The original train/validation/test split is retained. The second-stage head model was trained on original training look labels, so the splits were not pooled for nominally larger cross-validation.

Before computing new-model test scores, the observation length was fixed at five sampled points instead of ten. All samples remain real, five source frames apart, and strictly before a known decision point. All five input controls were retrained with seeds 0, 1, 2 and validation-only checkpoint/threshold selection.

| Protocol | Observed samples | Test people | Stay / Cross | Test windows |
|---|---:|---:|---:|---:|
| Original early reference | 10 | 28 | 3 / 25 | 206 |
| Short-window early expansion | 5 | 41 | 9 / 32 | 392 |
| Frozen original model, all-frame diagnostic | 10 | 91 | 13 / 78 | 2112 |

At 30 FPS, five samples span about 0.67 seconds between their first and last sample, compared with 1.5 seconds for ten samples. Shortening observation history changes the protocol; the expanded score is not the unchanged ten-sample model tested on 41 people.

The extraction cadence stays at one sample per five raw video frames. Five samples correspond to t-20, t-15, t-10, t-5, and t. This changes the number of observations, not the original frame-sampling interval.

Eligible short-window training/validation populations are 189/43 pedestrians, including 40/6 Stay tracks, with 1,985/300 windows.

## Main short-window results

| Inputs | Pedestrian AUC | Window AUC | Window balanced accuracy |
|---|---:|---:|---:|
| Box only | 0.7639 | 0.7548 | 67.71% |
| Box + body | 0.6354 | 0.7555 | 67.22% |
| Box + head | 0.7361 | 0.7673 | 70.52% |
| Box + spatial | 0.7882 | 0.8106 | 65.29% |
| Full fusion | 0.7639 | 0.7909 | 69.43% |

Full fusion pedestrian AUC is 0.7639, with a 95% video-cluster interval of 0.564-0.934. Box only is 0.7639. The paired full-minus-box AUC difference is approximately zero, with interval -0.131 to 0.163. The broader short-window experiment does not establish a pedestrian-AUC advantage for full fusion.

Spatial context has the largest AUC point estimate among these controls, but its paired interval also includes zero. Body/head additions do not consistently improve the metrics. Nine Stay test tracks still leave substantial uncertainty.

## Controlled comparison at the same old endpoints

To separate altered prediction times from model behavior, the two full-fusion models were also evaluated at the exact same 206 original endpoints, from the same 28 pedestrians:

| Full-fusion model | Pedestrian AUC | Window AUC | Window balanced accuracy |
|---|---:|---:|---:|
| Original, 10 samples | 0.8800 | 0.8404 | 79.05% |
| New, 5 samples | 0.9200 | 0.8410 | 83.27% |

The 0.92 score belongs only to the matched 28-person subset, not the expanded 41-person evaluation. It is not substituted for the broader result. Changing observation history also adds earlier endpoints and newly eligible people; changes in the pooled score cannot be attributed solely to increasing sample count.

A separate descriptive coverage breakdown is saved in `short_window_coverage_breakdown.csv`; it is not used to select models or thresholds.

## Frozen all-frame diagnostic

The original ten-sample checkpoints were applied to all eligible labeled test windows, retaining their original validation thresholds and normalization. Full-fusion pedestrian AUC is 0.4093, window AUC is 0.4964, and balanced accuracy is 49.12%.

This weak result does not support applying the early-trained model as a general all-phase classifier. The diagnostic includes post-decision and unanchored tracks; it is not a retrained all-frame benchmark and cannot be ranked against an all-frame-trained model.

The pre-decision subset of this diagnostic exactly reproduces the original 206 endpoints and their scores for every input variant. A frame-index or inference mismatch does not explain the all-frame difference.

| Diagnostic phase | Windows | People | Stay / Cross | Pedestrian AUC |
|---|---:|---:|---:|---:|
| pre_decision | 206 | 28 | 3 / 25 | 0.8800 |
| at_or_after_decision | 1014 | 51 | 13 / 38 | 0.5182 |
| unanchored | 892 | 40 | 0 / 40 | undefined (one class) |

Pedestrians can appear in both known-anchor time phases, so phase-specific person counts do not sum to the pooled count. The unanchored group has 40 Cross tracks and no Stay tracks, making its AUC undefined. A changed phase/population distribution is a possible contributor, not a causally established explanation.

## Interpretation

- The original 0.88 result remains an archived small-sample reference, not a robust general claim.
- The new early protocol covers 13 more people and triples the number of Stay cases, but also uses a shorter observation history.
- Full fusion has no demonstrated pedestrian-AUC improvement over box only in the expanded protocol.
- All-frame diagnostics reveal a temporal/population generalization limitation and are not relabeled as early-prediction results.
- The original split, upstream training boundary, checkpoints, input files, and old demos are preserved. No test result was used to retune this expansion.
- A genuinely larger ten-sample early benchmark still requires additional complete observations or independent data with suitable upstream model isolation.

## Saved files and verification

`evaluation_plan.json` records the plan before new training. `short_window_training/` contains 15 checkpoints, normalization parameters, features, predictions, and training histories. `analysis/` contains all-frame predictions, matched-endpoint scores, summaries, and phase counts.

`short_window_verification.json` checks 392 new early windows by recomputing checkpoint predictions, with maximum error below 1e-7. Six additional regression checks cover eligibility, gaps, weighted AUC against scikit-learn, paired video sampling, and endpoint matching.

All confidence intervals here use 3,000 paired video-cluster resamples with seed 20261129. Bootstrap randomness can produce small interval differences from the original archived report.

The four existing demo videos still show the original ten-sample model; they were not silently replaced with the new short-window checkpoints.
