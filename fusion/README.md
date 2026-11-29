# Source code map

Start with the root [README](../README.md), [model explanation](../docs/MODEL.md), and `manage.py` command entry point.

| File | Purpose |
|---|---|
| `data.py` | Restricted pose loading, box/body features, keyed joins, temporal windows |
| `jaad_inputs.py` | Enzo head-feature alignment and explicit missingness |
| `model.py` | Group encoders, two-layer Transformer, classifier |
| `run.py` | Training, validation-only checkpoint/threshold selection, three seeds, internal controls |
| `scene_extract.py` | Frozen segmentation/depth feature extraction, checked against the recorded source hash |
| `fetch_scene_models.py` | Download pinned upstream model revisions and verify file hashes |
| `demo.py` | Compute saved-model predictions and display/export replay |
| `display_track.py` | Offline replay geometry interpolation |
| `head_visual.py` | Head preview, box, and direction visualization with honest missingness |
| `scene_replay.py` | Exact-current-frame spatial lookup, without stale-map reuse |
| `cache_demo_scene.py` | Generate spatial maps for every requested replay frame |
| `verify_jaad.py` | Verify feature integrity and reproduce saved test-window predictions |
| `report_jaad.py` | Aggregate metrics, bootstrap, plot, and write English reports |
| `evaluation_expansion.py` | Frozen-model diagnostics, short-window summaries, paired video bootstrap, and matched endpoints |
| `expansion_report.py` | Write the expanded evaluation report and figures without retuning |
| `expansion_pipeline.py` | Reproduce the fixed five-sample expansion while preserving the original split and artifacts |
| `package_expansion.py` | Archive the separate expanded experiment with member checksums and English-only publication checks |

`pie_dataset.py`, `pie_pose.py`, `pie_fetch.py`, and `verify_pie.py` preserve the completed PIE body-pose implementation. JAAD also reuses their video-reading, JSON, and skeleton utilities. The completed PIE workflow adds `pie_features.py`, `pie_parallel.py`, and `pie_pipeline.py`; see [PIE results](../docs/PIE_FUSION.md).

The shared runtime now supports a selected CPU/CUDA device and PIE replay paths while retaining the original JAAD defaults. Saved JAAD features, checkpoints, and scores are unchanged; this update also adds the separate PIE workflow. Historical packaging scripts are retained in the local archive, rather than published here with workspace-specific assumptions.

Run existing checks after installing root dependencies:

```powershell
python -m unittest discover -s fusion -t . -p "test_*.py" -q
```

Use `python manage.py verify` for complete saved-feature and checkpoint verification. These checks establish implementation/file consistency, not large-sample generalization.
