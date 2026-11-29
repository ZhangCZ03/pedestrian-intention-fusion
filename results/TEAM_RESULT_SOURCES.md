# Teammate results: separate reference record

This record identifies sources without treating different evaluation protocols as a shared leaderboard.

## Sumin

The received pose archive supplies JAAD boxes, body keypoints, IDs, labels, and decision points. The Box + body row in this repository is a newly trained fusion-study control, not Sumin's original reported model result.

## Enzo

Source snapshot: [original crossing-result CSV](https://github.com/Chen-Yu-Chang/Pedestrian_Prediction/blob/b744e31d380d93e9e5644eb6f6d2b6f89332dd54/outputs_pose/results_transformer_cv_bbox_bbox%2Bhead.csv).

For `before_dp`, averaging the recorded folds and seeds gives:

| Inputs | Window AUC | Pedestrian AUC |
|---|---:|---:|
| Box | 0.860312 | 0.865047 |
| Box + head | 0.818564 | 0.822705 |

These are cross-validation results, unlike the current fixed held-out fusion evaluation. The upstream stage-two head model's original training exposure must also be considered when changing splits. Looking-at-car AUC evaluates a separate target and is not crossing AUC.

## Toiyob

The supplied table reports pre-decision pedestrian AUC with a rank-normalized seed ensemble. Its JAAD population is 38 Stay and 207 Cross:

| Inputs | Reported JAAD AUC |
|---|---:|
| Box only | 0.730 |
| Added road/sidewalk and distance | 0.777 |
| Added depth | 0.722 |
| All five spatial features | 0.758 |

Only his demo/table were available; complete training and feature files have not been integrated or independently verified. Splits, sampling, missingness, and aggregation details cannot all be established from the screenshot.

The independent spatial branch in this repository is not his reported module. This repository's 0.88 score is not evidence of outperforming his result under a common protocol.
