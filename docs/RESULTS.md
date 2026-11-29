# Results and evaluation scope

This document preserves the original ten-sample snapshot. The separate [expanded evaluation](EXPANDED_EVALUATION.md) covers 41 people with five-sample observations and does not reproduce an overall pedestrian-AUC advantage for full fusion. Its frozen all-frame diagnostic also reveals weak generalization beyond the original temporal scope.

## Supported conclusion

The prototype runs end to end. On the original small test set, full fusion improves the point estimates over box only. Spatial context is a promising additional input, but full fusion does not outperform every simpler combination on every metric. The broader follow-up limits the strength of this initial finding.

There are only three Stay pedestrians in the test set and one in validation. Scores and the chosen classification threshold can be sensitive to a few individuals. These results remain preliminary.

## Evaluation protocol

- JAAD, using the supplied pose archive's original train/validation/test split, verified disjoint by video.
- Ten observed samples per window, five source frames apart, with every sample present and the final frame strictly before the decision point.
- Three seeds per input combination; maximum 40 epochs, with checkpoint and threshold selection using validation only.
- Average the three models' probabilities before scoring. Pedestrian AUC additionally averages eligible window scores within each pedestrian.
- All five combinations use the same evaluated windows.

The rolling score aggregates eligible pre-decision windows. It does not mean prediction at a fixed one-, two-, or three-second lead time. Fixed-horizon records are saved separately in the JAAD training archive.

| Inputs | Pedestrian AUC | Window AUC | Window balanced accuracy |
|---|---:|---:|---:|
| Box only | 0.7600 | 0.7509 | 67.79% |
| Box + body | 0.8400 | 0.7583 | 61.05% |
| Box + head | 0.8400 | 0.8478 | 72.31% |
| Box + spatial | 0.8800 | 0.8824 | 70.57% |
| **Full fusion** | **0.8800** | **0.8404** | **79.05%** |

Exact values are in [JAAD_ablation.csv](../results/JAAD_ablation.csv). These are newly trained internal controls, not the original teammates' individual results.

Full fusion's 0.8800 is pedestrian AUC after averaging predictions across models. Averaging the three separate models' pedestrian AUCs instead gives about 0.8044; that is a different aggregation and must not be conflated with ensemble AUC.

## Sample counts

| Split | Original pedestrian tracks | Eligible early-prediction tracks | Stay / Cross | Windows |
|---|---:|---:|---:|---:|
| Train | 460 | 128 | 22 / 106 | 1,111 |
| Validation | 109 | 18 | 1 / 17 | 110 |
| Test | 115 | 28 | 3 / 25 | 206 |

Mutually exclusive exclusion reasons for the original 115 test tracks, applied in this order:

| Condition | Tracks | Interpretation |
|---|---:|---|
| Unknown crossing label | 14 | No reliable target for supervised scoring |
| Missing decision point | 48 | Cannot directly establish pre-decision timing; all-frame evaluation may still be possible |
| Fewer than ten prior samples | 22 | Recover observations or separately train/evaluate a shorter window |
| No complete contiguous window | 3 | Recover missing frames or change the missing-frame model |
| Included | 28 | Current early-prediction test |

A missing head or spatial modality is masked without removing the whole track. A missing complete temporal observation is a separate issue.

## Comparison with Enzo's evaluation coverage

Enzo's default five-fold evaluation groups by video after pooling the supplied splits. His saved pre-decision results contain 32-39 test pedestrians per fold and 175 distinct pedestrians across all five held-out folds.

Reapplying his window rules to the same fixed test archive yields 28 eligible pre-decision pedestrians as well, or 91 eligible all-frame pedestrians. The latter is an eligibility count, not a newly measured all-frame fusion result in this archive.

His boundary includes the decision frame; this study excludes it. The much larger overall coverage mainly comes from cross-validation. His stage-two head model was trained on the original training look labels, so a new crossing split must also isolate upstream head-model training from held-out evaluation.

## Interpreting the findings

1. Full fusion improves the current pedestrian-AUC point estimate from 0.76 to 0.88 and window balanced accuracy from about 67.8% to 79.0% over box only.
2. Box + spatial already reaches pedestrian AUC 0.88 and has window AUC 0.8824, above full fusion's 0.8404. Additional body/head inputs do not add AUC in this run.
3. Video-cluster bootstrap gives full fusion a pedestrian-AUC interval of approximately 0.634-1.000. Its paired improvement over box has an interval of approximately 0-0.333, including zero. This does not establish a reliable improvement.
4. Different teammate splits, boxes, windows, metric units, or seed aggregation prevent direct ranking against their reported numbers.

## Demo selection and limitations

0085, 0313, and 0237 reuse Enzo's example pedestrians. 0008 adds a Stay case with a valid early window; its false positives are retained. The target in 0237 has no complete pre-decision window, so its later predictions are not early-prediction success evidence.

Videos continue past the decision point for context, while the main early metric excludes those later windows. The main score uses all eligible test windows, not just the four demonstrated cases.

See [Status](STATUS.md) for remaining work.
