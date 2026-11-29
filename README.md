# Pedestrian Intention Fusion

This repository archives Chenzhe Zhang's fusion work for the 18-794 group project. A Transformer combines **bounding-box motion, body pose, head cues, and spatial context** to score whether a tracked pedestrian will cross.

**Updated November 29, 2026.** The JAAD prototype, internal comparisons, demos, and a separate expanded-coverage evaluation are complete. PIE Fusion is also complete on the official split. Final team protocol alignment and a larger ten-sample JAAD evaluation remain pending.

## Start here

| Goal | Open |
|---|---|
| Watch the results without installing software | [Demo videos](demos/README.md) |
| Understand the model, scores, Transformer, and AUC | [Model explained](docs/MODEL.md) |
| Understand the results and the 28-person test set | [Results and evaluation scope](docs/RESULTS.md) |
| Read the broader test and its less optimistic findings | [Expanded evaluation](docs/EXPANDED_EVALUATION.md) |
| Check completed and remaining work | [Project status](docs/STATUS.md) |
| Restore artifacts, run inference, or repeat training | [Setup and recovery](docs/RUN.md) |
| Check feature sources and contributions | [Sources and attribution](docs/SOURCES.md) |
| Watch PIE and inspect its 557-person evaluation | [PIE Fusion results](docs/PIE_FUSION.md) and [PIE videos](demos/pie/README.md) |
| Find the completed PIE body-pose data | [PIE pose archive](docs/PIE_POSE.md) |

## What is saved

- Aligned JAAD box/body inputs from Sumin and head features from Enzo.
- An independently implemented spatial extractor using road/sidewalk segmentation and relative depth. It is not a reproduction of Toiyob's unreleased implementation.
- A two-layer Transformer trained with three random seeds, with probabilities averaged at inference.
- Five controlled input-combination comparisons using the same test windows.
- Four videos showing body keypoints, head direction, segmentation, relative depth, and the actual fusion scores. Spatial panels are computed separately for all 689 displayed frames.
- Model checkpoints, input features, predictions, verification records, and the completed PIE pose archive.

## PIE Fusion update

The PIE experiment is complete: **557 held-out people (361 Stay / 196 Cross)**, **32,258 windows**, ten real samples per window, stride five, and endpoints strictly before the original crossing point. The official split is preserved and all checkpoints/thresholds use validation only.

| Our controlled input comparison | Pedestrian AUC | Window AUC | Window balanced accuracy |
|---|---:|---:|---:|
| Box only | **0.903** | 0.684 | 59.7% |
| Box + body | 0.827 | 0.650 | 60.1% |
| Box + head | 0.866 | **0.700** | **64.3%** |
| Box + spatial | 0.858 | 0.674 | 60.4% |
| Full fusion | 0.828 | 0.672 | 61.9% |

**Full fusion does not improve the main pedestrian-AUC metric here.** Its paired difference from box only is -0.0747, with a 95% video-cluster interval of -0.0993 to -0.0434. Window balanced accuracy is slightly higher than box only. The cause of the AUC decrease has not been established; the results are retained without test-driven retuning.

Body poses come from our earlier PIE extraction. Head cues use Enzo's existing frozen JAAD-trained student applied independently to PIE. Spatial cues use our independent frozen visual extractor; no unshared Toiyob features or Enzo PIE export are claimed. These control rows are our reruns, not teammates' reported scores.

[![PIE Fusion overview](demos/pie/preview.jpg)](demos/pie/PIE_fusion_overview.mp4)

Read the [full PIE analysis](docs/PIE_FUSION.md), watch [all four preselected cases](demos/pie/README.md), or download the [complete PIE experiment](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/pie-fusion-2026-11-29). Incorrect predictions remain in the videos. Absolute scores should not be ranked against JAAD or teammate tables with different protocols.

## JAAD demo preview

[![JAAD Fusion preview](demos/preview.jpg)](demos/JAAD_0313_fusion.mp4)

Open the [demo index](demos/README.md) to download an MP4 and play it locally. Watching the saved videos requires neither Python nor AWS.

**P(cross)** is the fusion output. **P(looking at car)** is a head-model input; these scores answer different questions.

## Expanded evaluation update

The original split is retained to avoid placing pedestrians seen during upstream head-model training into nominally held-out folds. A preselected five-sample model was retrained to include shorter pre-decision tracks. The cadence remains one sample per five raw frames.

| Full-fusion evaluation | People | Stay / Cross | Windows | Pedestrian AUC |
|---|---:|---:|---:|---:|
| Original ten-sample early snapshot | 28 | 3 / 25 | 206 | 0.880 |
| New five-sample early evaluation | 41 | 9 / 32 | 392 | 0.764 |
| Frozen original model, all-frame diagnostic | 91 | 13 / 78 | 2,112 | 0.409 |

In the broader short-window test, **full fusion and box only both have pedestrian AUC 0.764**. A reliable fusion advantage is not established. Observation length and the evaluation population both change; the two early scores cannot be read as a pure effect of increasing sample count. On the same original 206 endpoints, the short model has pedestrian AUC 0.92, which is a separate 28-person result rather than the 41-person score.

The poor frozen all-frame score is retained. It includes post-decision/unanchored observations, uses no all-frame retraining, and is not an early benchmark. Its pre-decision subset reproduces the original scores.

See the [complete expanded report](docs/EXPANDED_EVALUATION.md), [result files](results/expanded/), and [new model/results attachment](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/evaluation-expansion-2026-11-29). The four existing demo videos still use the original ten-sample model.

## Original ten-sample snapshot results

Every row below is a predictor trained within this fusion study. These are internal controls, not the teammates' separately reported results. Metrics use the average predictions of three models, evaluated on the same strictly pre-decision windows.

| Inputs | Pedestrian AUC | Window AUC | Window balanced accuracy |
|---|---:|---:|---:|
| Box only | 0.760 | 0.751 | 67.8% |
| Box + body | 0.840 | 0.758 | 61.1% |
| Box + head | 0.840 | 0.848 | 72.3% |
| Box + spatial | 0.880 | 0.882 | 70.6% |
| **Full fusion** | **0.880** | **0.840** | **79.0%** |

The main test contains **206 windows from 28 pedestrians: 3 Stay and 25 Cross**. These are small-sample preliminary results. Full fusion improves the point estimates over box only, but box + spatial already matches its pedestrian AUC and has higher window AUC. Adding every input does not improve every metric.

The results do not establish a reliable improvement or a ranking against teammates using different protocols. The main score aggregates eligible pre-decision windows; it is not a fixed one-, two-, or three-second-ahead score. See [evaluation details](docs/RESULTS.md).

## Repository and downloadable artifacts

- **This repository:** English documentation, source code, result tables, figures, and JAAD/PIE demonstration videos.
- **[Release attachments](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/archive-2026-11-29):** JAAD checkpoints/features, PIE pose data, and a single-file project backup containing both.
- **[PIE Fusion Release](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/pie-fusion-2026-11-29):** the complete separate PIE experiment, including 15 checkpoints, keyed features, predictions, and demos. Earlier JAAD releases remain unchanged.
- Raw JAAD/PIE videos, Python environments, and AWS credentials are excluded. Source clips are needed only to render new replays, not to watch saved videos or verify saved predictions.

## Command entry point

See [Setup and recovery](docs/RUN.md) for installation and artifact downloads.

```powershell
python manage.py info
python manage.py restore --archive downloads/JAAD_fusion_results.zip
python manage.py verify
python manage.py demo --video 0085 --videos "D:\Datasets\JAAD_clips"
```

`info` and `restore` require only Python's standard library. Model verification, replay, and training require `requirements.txt`. The [code map](fusion/README.md) explains the source files.

Archiving and English documentation do not change the saved numeric features, checkpoints, or prediction scores.
