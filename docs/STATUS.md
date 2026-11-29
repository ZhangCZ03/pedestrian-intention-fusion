# Project status

Snapshot: November 29, 2026.

## Completed JAAD work

- Aligned box, body, head, and independently extracted spatial features; verified video, pedestrian, frame, and split identities.
- Extracted spatial features for 319 videos, 12,995 sampled frames, and 23,012 pedestrian records.
- Trained a two-layer, four-head full-fusion Transformer with approximately 77,000 parameters.
- Trained five input combinations with three seeds each: 15 saved prediction models.
- Completed strictly pre-decision evaluation, internal controls, validation-only model/threshold selection, and video-cluster bootstrap.
- Exported four demos with actual predictions and display-frame records.
- Calculated spatial maps separately for all 689 displayed frames to remove stale-map replay lag.
- Saved checkpoints, features, verification records, and contributor attribution.

## Completed PIE work

- Extracted body pose for 53 videos and 1,842 pedestrians: 147,831 sampled records.
- Saved crossing-point and critical-point metadata variants, along with original event fields.
- Verified saved archives, IDs, coordinates, schema, and missing-data states.

## Remaining work

1. Align the team's final protocol: data and splits, box source, window duration, decision boundary, metric unit, and seed aggregation.
2. Strengthen early-prediction evaluation beyond the current 28 pedestrians, including only three Stay cases. Any resplitting must also protect upstream head-model isolation.
3. Optionally add all-frame evaluation, reported separately from early prediction. This archive does not claim a new all-frame fusion score.
4. Finish the group report and final presentation, retaining the small-sample limitations.
5. Complete PIE Fusion: full multimodal alignment, training, and evaluation have not been done.

More demos can be rendered from eligible tracks without retraining Fusion, but require the corresponding exact-frame spatial replay maps.

## Contribution statement

This work covers input alignment, explicit missing-modality handling, Transformer fusion, training/evaluation, controlled comparisons, visualization, independent spatial extraction, and PIE pose extraction.

The upstream JAAD box/body and head inputs remain credited to Sumin and Enzo. Toiyob's original training code/features have not been integrated. Current status is a runnable prototype with preliminary experiments, not a finalized team benchmark.
