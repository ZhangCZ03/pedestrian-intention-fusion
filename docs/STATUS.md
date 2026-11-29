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
- Added a separately retrained five-sample early evaluation: 41 people, 9 Stay cases, and 392 windows, with 15 additional checkpoints.
- Evaluated the original frozen models on 91 all-frame tracks as a diagnostic, retaining the weak result rather than relabeling it as early success.
- Compared the two full-fusion models at the same original 206 endpoints, with paired video-cluster intervals.

## Completed PIE work

- Extracted body pose for 53 videos and 1,842 pedestrians: 147,831 sampled records.
- Saved crossing-point and critical-point metadata variants, along with original event fields.
- Verified saved archives, IDs, coordinates, schema, and missing-data states.

- Extracted independent head/spatial features while retaining all 147,831 source keys.
- Trained all five input comparisons with three seeds: 15 PIE checkpoints.
- Evaluated 32,258 strict pre-decision windows from 557 held-out people.
- Recomputed all checkpoint scores on GPU/CPU; checked 159 real head crops and local CPU portability.
- Exported four 30-FPS demonstrations and a combined overview with all prediction errors retained.
- Saved the negative pedestrian-AUC comparison against box only, plus the small window balanced-accuracy increase.
- Published a separate complete PIE experiment archive; original JAAD artifacts remain unchanged.

## Remaining work

1. Align the team's final protocol: data and splits, box source, window duration, decision boundary, metric unit, and seed aggregation.
2. Build a genuinely larger ten-sample JAAD early benchmark. The five-sample follow-up improves coverage to 41 people, but changes observation length and still has only nine Stay cases. Any resplitting must also protect upstream head-model isolation.
3. Investigate the weak frozen all-frame diagnostic. A separately trained all-frame benchmark has not been run; all-frame results must remain distinct from early prediction.
4. Finish the group report and final presentation, retaining the small-sample limitations.
5. Investigate the PIE Fusion AUC decrease using training/validation analyses or newly held-out data, without tuning to the published test scores.

More demos can be rendered from eligible tracks without retraining Fusion, but require the corresponding exact-frame spatial replay maps.

## Contribution statement

This work covers input alignment, explicit missing-modality handling, Transformer fusion, training/evaluation, controlled comparisons, visualization, independent spatial extraction, and PIE pose extraction.

The upstream JAAD box/body and head inputs remain credited to Sumin and Enzo. Toiyob's original training code/features have not been integrated. Current status is a runnable prototype with preliminary experiments, not a finalized team benchmark.
