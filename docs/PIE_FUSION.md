# PIE fusion results

## Scope and ownership

This is the Fusion contribution: a small Transformer learns how to combine boxes, body pose, head cues, and visual spatial context. The single-input additions below are our controlled reruns using the same pipeline; they are not the independently reported scores of other group members.

- Body: our earlier PIE extraction using official annotated pedestrian boxes and frozen YOLO pose predictions.
- Head: Enzo's existing JAAD-trained frozen student, applied independently to PIE head crops from our poses. No PIE head fine-tuning or unshared Enzo PIE features are claimed.
- Spatial: our independent frozen SegFormer/Depth Anything visual extractor, following the same approach used in our JAAD experiment. This does not reproduce Toiyob's unavailable training files.
- Fusion: trained from scratch on PIE training windows, with three seeds (0, 1, 2) averaged at inference.

## Fixed evaluation protocol

The official original split is retained: train sets 01/02/04, validation sets 05/06, held-out test set 03. Each window contains ten real sampled points, five original video frames apart. Its last frame is strictly earlier than the original crossing_point anchor. No missing anchors or frames are invented, and no short-window expansion is needed.

All normalization uses only unique frames used by training windows. Checkpoints are chosen by validation AUC; decision thresholds are chosen from validation scores. The test split does not select settings, checkpoints, thresholds, or demonstration clips.

| Split | People | Stay / Cross | Windows |
|---|---:|---:|---:|
| train | 571 | 346 / 225 | 31851 |
| val | 175 | 123 / 52 | 7425 |
| test | 557 | 361 / 196 | 32258 |

The Fusion architecture is unchanged from our ten-sample JAAD setup: each feature group has a small encoder, the combined token has 64 values, and two Transformer encoder layers use four attention heads and 128-value feed-forward blocks. Mean pooling and a linear classifier produce one crossing logit, converted to a probability-like score with sigmoid. Random modality dropout is 0.15 during training. The three independently trained models are averaged; their scores are not calibrated probability estimates.

## Results on the same held-out endpoints

Pedestrian AUC first averages all eligible early-window scores for each person, then compares Cross versus Stay people. Window AUC treats windows as records. These are different metrics; overlapping windows are not independent people. Balanced accuracy below is measured over windows at the validation-selected threshold.

| Inputs in our controlled rerun | Pedestrian AUC | 95% video-cluster interval | Window AUC | Window balanced accuracy |
|---|---:|---:|---:|---:|
| Box only | 0.9030 | 0.854–0.938 | 0.6839 | 59.74% |
| Box + body | 0.8265 | 0.775–0.867 | 0.6504 | 60.12% |
| Box + head | 0.8664 | 0.812–0.908 | 0.7003 | 64.32% |
| Box + spatial | 0.8580 | 0.811–0.895 | 0.6740 | 60.40% |
| Full fusion | 0.8282 | 0.792–0.864 | 0.6719 | 61.94% |

Full fusion uses the validation-selected threshold 0.3785 for the CROSS/STAY label in demonstrations; AUC itself does not depend on that threshold.

Full fusion minus box-only pedestrian AUC: -0.0747, paired 95% video-cluster interval -0.099 to -0.043.

The paired interval is below zero: full fusion performs worse than box only within this held-out PIE setup.

Intervals use 3,000 paired video-cluster bootstrap draws (seed 20261129); 3,000 contain both classes. They reflect resampling of this held-out set, not a complete estimate of training or population uncertainty.

## Fixed lead-time checks

One real window per eligible person is selected at each requested lead time. Eligibility changes with the amount of available history; these subsets are not interchangeable.

| Lead time | People | Stay / Cross | Pedestrian AUC | Window AUC |
|---|---:|---:|---:|---:|
| 1s | 493 | 330 / 163 | 0.8624 | 0.8624 |
| 2s | 436 | 293 / 143 | 0.7663 | 0.7663 |
| 3s | 388 | 261 / 127 | 0.7275 | 0.7275 |

## Demonstrations and limits

Four distinct test-video tracks were selected from visible-face/size metadata before fusion scores: two Cross and two Stay. Prediction errors remain in the videos. Predictions use only past/current sampled feature rows. Per-frame geometry interpolation is for offline display only; road/depth panels correspond to the exact displayed source frame. These are cached-feature replays, not a live end-to-end camera system. Post-decision tail scores, where displayed, are outside the early-prediction evaluation.

PIE provides official annotated boxes here, while our JAAD experiment used its supplied detected boxes. Dataset populations, anchors, and sampling rules also differ. Absolute AUC values cannot be used to rank our model against teammates' independently reported tables or to attribute cross-dataset changes solely to fusion.

The transferred head output is a model score, not validated PIE gaze accuracy. Relative depth is dimensionless, not physical distance. Missing head/body groups are explicitly masked rather than interpreted as measured zeros.

## Files in the downloadable experiment archive

- `training/`: 15 checkpoints, histories, normalization, frame/window tables, and predictions.
- `features/`: keyed head/spatial CSVs, extractor settings, source-video hashes and exact-frame demo maps.
- `report/comparison.csv` and `report/pedestrians_*.csv`: auditable comparisons and one score per person.
- `verification.json`: fresh GPU and CPU reloads of all checkpoints, input-key/scaler checks and real head-crop inference checks; numerical cross-device differences are recorded explicitly.
- `demos/`: four MP4s plus scores and frame metadata.
- `PIE_fusion_overview.mp4`: all four clips in their original preselected order.
- `inputs/` and `source/`: inputs needed to restore the experiment and the source used. Raw PIE videos remain in the AWS cache and are not bundled.
- `MANIFEST.json`: SHA-256 and size of every bundled file. No credentials, AWS keys, or raw source videos are included.

The experiment was completed and verified locally before this publication. Its original plan/verification records retain `github_updated: false`; that field records their creation state, not the current availability of this release.

Download the [verified complete experiment](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/pie-fusion-2026-11-29) or inspect [repository result files](../results/pie/) and [demo videos](../demos/pie/README.md).
