# How the fusion model scores a pedestrian

## The prediction task

For one tracked pedestrian, the model reads a recent sequence of numeric features and produces a crossing score. Upstream visual models extract those features before replay.

Each observation window contains 10 sampled points, spaced five original video frames apart. At 30 FPS, the first and last samples span about 1.5 seconds. Timing uses each source video's measured FPS.

That describes the original JAAD demo model and the completed PIE model. The [expanded experiment](EXPANDED_EVALUATION.md) uses five sampled points with the same five-frame spacing, about 0.67 seconds between endpoints at 30 FPS. Extraction frequency and observation-window length are different settings.

| Input | Meaning | Features per sample |
|---|---|---:|
| Box | Position, motion, area change, aspect ratio | 6 |
| Body | Positions, confidence, and movement of 17 keypoints | 85 |
| Head | Orientation, looking score, orientation change, availability | 6 |
| Spatial | Road/sidewalk below the feet, road-edge distance, relative depth | 6 |

Missing modalities have explicit availability indicators. An unavailable head does not remove the whole pedestrian. If the ten required sampled frames do not exist, the replay waits rather than inventing a complete window.

## From features to a score

1. Standardize each input using statistics from frames actually used in training windows.
2. Encode each input group into a 16-number summary, together with an availability flag.
3. Combine the summaries into one 64-number token per time point and add sequence-order information.
4. Apply two Transformer layers, each with four attention heads. Attention learns relationships between the ten observed time points; all heads can use the complete fused information.
5. Average the transformed tokens and apply a linear classifier followed by a sigmoid to obtain a score between zero and one.

The model learns relationships from labeled training examples. It does not use a manually assigned rule such as a fixed percentage for the head or body. All time points in an inference window have already been observed; the main evaluation requires its final frame to be strictly before the decision point.

## Why there are three models

The same full-fusion architecture was trained with seeds 0, 1, and 2. Inputs and architecture match, while initialization, data order, and stochastic training differ. Their probabilities are averaged. For illustration, 0.8, 0.7, and 0.9 average to 0.8; these example numbers are not measured predictions.

The saved validation-selected threshold is **0.3254832923**. Scores at or above it display CROSS; lower scores display STAY. Test labels were not used to choose this threshold.

That threshold belongs to the original demo model. The five-sample follow-up selects its own threshold on validation, approximately **0.414601** for full fusion; the original checkpoints and demo threshold remain unchanged.

The separate PIE full-fusion model selects threshold **0.3784925** on PIE validation scores. Thresholds are specific to each saved experiment. See [PIE results](PIE_FUSION.md).

P(cross) expresses the model's crossing tendency. Dedicated probability calibration has not been performed, so a score of 0.8 should not be interpreted as a guaranteed 80% real-world frequency.

## Head score versus fusion score

- **P(looking at car):** a head-model feature supplied by Enzo.
- **P(cross):** the output of the complete fusion model.

Looking at traffic can accompany either waiting or crossing, so the head score is evidence for the fusion model rather than a direct replacement for its output.

## What the replay displays

Person boxes, head regions, and keypoints are interpolated between cached samples for smooth offline replay. This geometry may use the next cached sample and is display-only.

Spatial panels use segmentation and depth calculated independently on every displayed source frame. All 689 frames in the four examples have exact-frame maps. These maps are separate display assets: the original sampled feature table and model predictions remain unchanged.

The right panel identifies the sampled frame supplying the model inputs. The spatial panel captions identify the current source frame. Ground-truth annotations are displayed separately and never passed to the classifier.

Replay runs the saved small fusion models on cached features. It does not claim that every upstream visual model runs live during playback.

## AUC and the two evaluation units

AUC measures whether Cross samples receive higher scores than Stay samples: 0.5 is chance-level ranking and 1.0 is perfect ranking on the evaluated samples. AUC is not classification accuracy.

- **Window AUC:** each ten-point observation window is one record. One pedestrian can contribute many records.
- **Pedestrian AUC:** average eligible window scores per pedestrian, then count each pedestrian once.
- **Balanced accuracy:** average the recall of Cross and Stay at the selected classification threshold. The reported value is window-level.

For one pedestrian with window scores 0.4, 0.6, and 0.8, window evaluation retains three records; pedestrian evaluation first averages them to 0.6 and retains one. See [Results](RESULTS.md) for the measured values and scope.
