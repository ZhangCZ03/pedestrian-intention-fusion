# JAAD Fusion demo videos

Download an MP4 and open it in a local player. Videos run at source speed and retain actual predictions and errors.

These videos use the original ten-sample checkpoints. The later [five-sample expanded evaluation](../docs/EXPANDED_EVALUATION.md) is a separate experiment; it does not silently replace the demo models.

| Video | Target pedestrian | Ground truth | Scope |
|---|---|---|---|
| [0313](JAAD_0313_fusion.mp4) | `0_313_2452b` | Cross | Reuses Enzo's example; eligible pre-decision windows |
| [0085](JAAD_0085_fusion.mp4) | `0_85_460b` | Cross | Reuses Enzo's example; includes occlusion and unavailable cues |
| [0008](JAAD_0008_fusion.mp4) | `0_8_44b` | Stay | Additional eligible example; some early false positives are retained |
| [0237](JAAD_0237_fusion.mp4) | `0_237_1833b` | Stay | No complete pre-decision window in the source pose archive; later scores are not early-prediction success evidence |

## Reading the display

- Main view: person box, body keypoints, head region, and direction arrow.
- Head inset: current-frame location preview, with unavailable cues explicitly marked.
- P(cross): the complete Fusion output.
- P(looking at car): the head-model input.
- Inputs at frame: the sampled time supplying the model inputs.
- Bottom panels: current-frame segmentation and relative depth. Visual boundaries may still contain encoder estimation errors.
- Annotation: ground truth displayed for interpretation, excluded from classifier inputs.

All 689 displayed spatial frames were inferred separately. Tracking geometry is interpolated for offline replay only; original sampled model features and predictions are unchanged.

The model needs ten complete sampled frames. Short initial observations or track gaps display a waiting state. A missing head alone is masked while other cues remain usable.

Matching CSV files contain actual sampled predictions. `*_render.json` records the spatial display frames. Images are previews, not extra evaluation samples.

The reported experiment uses all eligible test windows, not only these four videos. See [Results](../docs/RESULTS.md).
