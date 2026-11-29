# PIE Fusion result files

The official held-out set contains **557 pedestrians (361 Stay / 196 Cross)** and **32,258 strict pre-crossing-point windows**, each with ten sampled points at stride five.

- Full-fusion pedestrian AUC: **0.8282**; box-only pedestrian AUC: **0.9030**.
- Paired full-minus-box pedestrian-AUC interval: **-0.0993 to -0.0434**. Full fusion underperforms box only in this held-out setup.
- Full-fusion window balanced accuracy: **61.94%**, versus **59.74%** for box only. Performance is metric-dependent; these are not accuracy percentages inferred from AUC.

All five rows in `comparison.csv` are our controlled reruns on identical endpoints, not teammates' separately reported scores. Test scores were not used to retune this experiment.

Read the [English analysis](../../docs/PIE_FUSION.md), watch the [four-case overview](../../demos/pie/PIE_fusion_overview.mp4), or download the [complete checkpoints/features archive](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/pie-fusion-2026-11-29).

`evaluation_plan.json` and the verification records were created before publication; their `github_updated: false` flags preserve that historical state. Current publication information is in `publication.json`.
