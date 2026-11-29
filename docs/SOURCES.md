# Sources and attribution

## Fusion work

Chenzhe Zhang ([ZhangCZ03](https://github.com/ZhangCZ03)) contributed feature alignment, Transformer fusion, training, internal evaluation, demos, and archiving, with an independently implemented spatial extractor and PIE body-pose extraction.

## JAAD box and body inputs

- Team contribution: Sumin.
- Midterm source: [use08174/pedestrian-intention](https://github.com/use08174/pedestrian-intention).
- Input: shared `pose_pickles.zip`, retaining its IDs, original frames, and train/validation/test split.
- Original archive SHA-256: `f3a0d95ed31689fba02ad805ffae6d57bce77b0ef0aadae184243463fae9723c`.
- Original copyright notice: [upstream license](../licenses/SUMIN_UPSTREAM_LICENSE.txt).

## JAAD head inputs

- Team contribution: Chen-Yu Chang (Enzo).
- Source: [Chen-Yu-Chang/Pedestrian_Prediction](https://github.com/Chen-Yu-Chang/Pedestrian_Prediction), reference snapshot `b744e31d380d93e9e5644eb6f6d2b6f89332dd54`.
- Inputs: `head_train.pkl`, `head_val.pkl`, and `head_test.pkl` from his shared archive, joined by video, pedestrian, and original frame number.
- Head-crop placement and direction-arrow conventions reference his implementation. The [MIT license](../licenses/ENZO_LICENSE.txt) is retained.
- His Student and Teacher were not retrained for this JAAD fusion experiment. No unavailable Teacher outputs were fabricated.

## PIE inputs and Fusion

- Body: our earlier official-box PIE pose extraction, using the unchanged crossing-point archive.
- Head: Enzo's existing JAAD-trained frozen student, independently applied to PIE crops derived from our body poses. The student/rotation code and MIT notice are preserved under `fusion/vendor/enzo_head/`.
- Checkpoint SHA-256: `f8f735a731fb21d2b113cee23ef8708517c97cd6b37668e8bbf1e8095606e249`.
- No PIE head fine-tuning or unshared Enzo PIE export is claimed.
- Spatial: our independent frozen visual extractor, using the same pinned segmentation/depth models as JAAD.
- Fusion: trained from scratch on the official PIE training split; no JAAD Fusion checkpoint was reused.

## Spatial input

Toiyob supplied demonstration media and a result table, but his original training code and features have not been integrated. The current spatial branch is an independent implementation and is attributed accordingly.

Road-location and depth cues were inspired by Dong et al., [Pedestrian Cross Forecasting with Hybrid Feature Fusion](https://proceedings.mlr.press/v222/dong24a.html), PMLR 222, 2024. This Transformer and evaluation are not a reproduction of that paper or Toiyob's method.

Frozen visual models:

- [NVIDIA SegFormer-B0 Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024), revision `21b3847fae21ddee674abd31129307b6a1235bd9`.
- [Depth Anything V2 Small HF](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), revision `5426e4f0f36572d16453bbda7a8389317b1bef99`.

Exact file hashes are in [scene_models_manifest.json](../metadata/scene_models_manifest.json). Upstream model/data terms continue to apply.

## Datasets and third-party notices

- JAAD: [ykotseruba/JAAD](https://github.com/ykotseruba/JAAD). The related tools' [license](../licenses/JAAD_TOOLS_LICENSE.txt) is preserved.
- PIE: [aras62/PIE](https://github.com/aras62/PIE). Pose extraction uses a frozen YOLO26x-pose model and official boxes.
- Demo frames come from JAAD and PIE. Full source video datasets are not redistributed in this repository.

Third-party license texts are preserved without granting new rights to third-party data or weights.

## How to attribute results

The five reported control rows are models trained in this fusion study. They do not replace the teammates' individual experimental results. Different protocols are not presented as a common leaderboard.

See [the teammate reference record](../results/TEAM_RESULT_SOURCES.md) for the separate source context.
