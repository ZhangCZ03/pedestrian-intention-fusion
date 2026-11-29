# Saved PIE body-pose data

This is a completed body-pose input branch, not a completed PIE Fusion model.

| Item | Count |
|---|---:|
| Official PIE videos | 53 |
| Pedestrians | 1,842 |
| Sampled pedestrian-frame records | 147,831 |
| Records with at least one reliable keypoint | 111,591, approximately 75.5% |

The percentage describes extraction coverage, not pose-estimation accuracy. Missing pose records retain their original identities and explicit status flags.

## Two event-point variants

The `data/` directory inside `PIE_pose_results.zip` contains:

- `PIE_pose_pickles_crossing_point.zip`
- `PIE_pose_pickles_critical_point.zip`

They contain the same body predictions and differ only in the event metadata used for `dp`. Select the team-agreed convention; do not combine them as independent samples.

Each contains `pose_train.pkl`, `pose_val.pkl`, and `pose_test.pkl`. Fields include video/pedestrian IDs, original frame number, box and 17 keypoints in the stretched 640x640 coordinate convention, decision point, and crossing label.

Train uses set01/set02/set04, validation set05/set06, and test set03, with 880, 243, and 719 pedestrians respectively.

Extraction uses frozen YOLO26x-pose and official PIE boxes. This box source differs from the JAAD prototype, so future PIE controls must use a consistent source within the comparison.

## Recovery

Download `PIE_pose_results.zip` from the [Release](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/archive-2026-11-29), or use the copy included in `downloads/` of the single-file backup:

```powershell
python manage.py restore --archive downloads/PIE_pose_results.zip
```

It restores to `artifacts/pie-pose/`. Read `summary/RESULTS.txt` first. Original event fields are retained under `metadata/` to support later protocol decisions.

Pose outputs are saved independently of AWS instance state. Original source videos are not included in the pose archive.
