# PIE Fusion demonstrations

Watch the [overview containing all four cases](PIE_fusion_overview.mp4), or download individual MP4s:

| Case | Ground-truth outcome | Video |
|---|---|---|
| 1 | Cross | [3_15_829](01_cross_3_15_829.mp4) |
| 2 | Stay | [3_19_994](02_stay_3_19_994.mp4) |
| 3 | Cross | [3_13_813](03_cross_3_13_813.mp4) |
| 4 | Stay | [3_10_669](04_stay_3_10_669.mp4) |

[![Four preselected PIE cases](preview.jpg)](PIE_fusion_overview.mp4)

The four tracks were selected by visible-face/size metadata before Fusion predictions. Incorrect predictions remain in the videos. These clips illustrate behavior; they are not a random-sample accuracy estimate.

The main panel shows the tracked pedestrian, pose, and head cue. Lower panels show road/sidewalk segmentation and relative depth for the exact displayed frame. The right panel shows the three-model Fusion score and the validation-selected threshold (**0.37849**), followed by reference annotations.

Videos run at the original **30 FPS**. Geometry interpolation is only for offline display; Fusion uses real past/current sampled inputs. These are cached-feature replays, not live end-to-end camera inference. Post-decision tail frames are excluded from the early benchmark. Source videos and Python are not needed to watch the MP4s.

See [PIE results](../../docs/PIE_FUSION.md). The [Release](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/pie-fusion-2026-11-29) includes all four clips, the overview, features, source, and checkpoints.
