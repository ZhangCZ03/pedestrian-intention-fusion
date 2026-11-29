"""Verify JAAD cue identities, geometry bounds and checkpoint predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import KEYS, join_external, read_archive
from .demo import DemoModel
from .jaad_inputs import HEAD_COLUMNS
from .scene_extract import SCENE_COLUMNS


def verify_inputs(pose, head, scene, video_index):
    pose, head, scene, video_index = map(Path, [pose, head, scene, video_index])
    info = json.loads((scene / "result_summary.json").read_text())
    if not info.get("done") or not (scene / "COMPLETE").exists():
        raise ValueError("Spatial extraction is not complete")
    source = read_archive(pose)
    csv = scene / "scene_features.csv"
    if hashlib.sha256(csv.read_bytes()).hexdigest() != info["scene_sha256"]:
        raise ValueError("Spatial CSV differs from completed extraction")
    table = pd.read_csv(csv, dtype={"video_id": str, "ped_id": str})
    if set(table.columns) != set(KEYS + SCENE_COLUMNS) or table.duplicated(KEYS).any():
        raise ValueError("Invalid spatial schema or duplicate keys")
    all_source = pd.concat([t[KEYS] for t in source.values()], ignore_index=True)
    match = all_source.merge(table[KEYS], on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not (match._merge == "both").all():
        raise ValueError("Spatial identities differ from source data")
    values = table[SCENE_COLUMNS].to_numpy()
    finite = np.isfinite(values)
    if not (finite.all(axis=1) | np.isnan(values).all(axis=1)).all():
        raise ValueError("Partial/invalid spatial missingness")
    good = table.loc[finite.all(axis=1)]
    for name in ["road_fraction", "sidewalk_fraction"]:
        if not good[name].between(0, 1).all():
            raise ValueError("Invalid semantic fraction")
    if (good.road_fraction + good.sidewalk_fraction > 1.000001).any():
        raise ValueError("Semantic fractions overlap")
    if not good.signed_road_distance_h.between(-2, 2).all() or not good.road_visible.isin([0, 1]).all():
        raise ValueError("Invalid road geometry")
    if (good[["relative_nearness", "relative_depth_spread"]].to_numpy() < 0).any():
        raise ValueError("Invalid inverse depth statistics")
    fps = json.loads(video_index.read_text())
    for vid, rate in info["source_video_fps"].items():
        if abs(rate - fps[vid]["fps"]) > 1e-6:
            raise ValueError("Source FPS differs between extraction and evaluation")
    coverage = {}
    for split, base in source.items():
        _, hp = join_external(base, head, HEAD_COLUMNS)
        _, sp = join_external(base, csv, SCENE_COLUMNS)
        coverage[split] = {"source_rows": len(base), "head_available": int(hp.sum()), "spatial_available": int(sp.sum())}
        if int(sp.sum()) != info["coverage"][split]["available"]:
            raise ValueError("Spatial coverage changed after download")
    extractor = Path(__file__).with_name("scene_extract.py")
    if hashlib.sha256(extractor.read_bytes()).hexdigest() != info["configuration"]["extractor_sha256"]:
        raise ValueError("Local extraction implementation differs from the recorded run")
    if hashlib.sha256(pose.read_bytes()).hexdigest() != info["configuration"]["source_sha256"]:
        raise ValueError("Base pose archive changed")
    return {"input_features_verified": True, "rows": len(all_source), "coverage": coverage,
            "all_cue_keys_match": True, "all_scene_bounds_checked": True,
            "source_fps_matches": True, "scene_source_checksum_matches": True,
            "extractor_code_matches_recorded_version": True}


def verify_run(run):
    run = Path(run)
    torch.set_num_threads(2)
    model = DemoModel(run)
    expected = pd.read_csv(run / "predictions_full_fusion_test_rolling.csv", dtype={"video_id": str, "ped_id": str})
    actual = np.asarray([model.predict(r.video_id, r.ped_id, int(r.end_frame)) for r in expected.itertuples()])
    if not np.isfinite(actual).all():
        raise ValueError("Live demo cannot predict an evaluated window")
    np.testing.assert_allclose(actual, expected.p_cross, rtol=2e-6, atol=2e-6)
    with np.load(run / "windows_test.npz", allow_pickle=False) as archive:
        indices = archive["rolling"]
    metadata = model.table.iloc[indices.reshape(-1)]
    if not (metadata.frame.to_numpy().reshape(indices.shape) < expected.dp.to_numpy()[:, None]).all():
        raise ValueError("Evaluation includes current/future decision frames")
    return {"checkpoint_roundtrip_verified": True, "evaluated_windows": len(expected),
            "max_abs_prediction_error": float(np.max(np.abs(actual - expected.p_cross))),
            "all_test_windows_strictly_before_decision": True,
            "live_demo_computes_the_saved_models_predictions": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--video-index", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify_inputs(args.pose, args.head, args.scene, args.video_index)
    if args.run:
        result.update(verify_run(args.run))
        result["verified"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
