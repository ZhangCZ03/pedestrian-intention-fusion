"""Independent, frozen visual spatial features for the supplied JAAD pose rows.

Inspired by Dong's location/depth cues. This is not a reproduction of that paper
or Toiyob's extractor. Depth Anything V2 Small predicts relative inverse depth,
so our depth features are dimensionless; they must never be described as metres.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data import KEYS, join_external, read_archive
from .pie_dataset import json_write
from .pie_pose import read_selected_frames

SCENE_COLUMNS = ["road_fraction", "sidewalk_fraction", "signed_road_distance_h",
                 "road_visible", "relative_nearness", "relative_depth_spread"]


def spatial_features(labels, inverse_depth, box):
    """Box is in the original archive's stretched 640x640 coordinates."""
    labels, inverse_depth = np.asarray(labels), np.asarray(inverse_depth, np.float32)
    if labels.ndim != 2 or labels.shape != inverse_depth.shape:
        raise ValueError("Segmentation and depth grids must align")
    if not np.isfinite(inverse_depth).all() or (inverse_depth < 0).any():
        raise ValueError("Invalid relative depth map")
    height, width = labels.shape
    x1, y1, x2, y2 = np.asarray(box, float) * [width / 640, height / 640, width / 640, height / 640]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid person box")
    body_h, body_w = y2 - y1, x2 - x1
    centre_x = (x1 + x2) / 2
    fx0 = int(np.clip(np.floor(centre_x - .2 * body_w), 0, width - 1))
    fx1 = int(np.clip(np.ceil(centre_x + .2 * body_w), fx0 + 1, width))
    fy0 = int(np.clip(np.floor(y2), 0, height - 1))
    fy1 = int(np.clip(np.ceil(y2 + .08 * body_h), fy0 + 1, height))
    foot = labels[fy0:fy1, fx0:fx1]
    road = labels == 0
    seen = bool(road.any())
    px, py = int(np.clip(round(centre_x), 0, width - 1)), fy0
    if seen and not road.all():
        outside = cv2.distanceTransform((~road).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        inside = cv2.distanceTransform(road.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        signed = float((outside[py, px] - inside[py, px]) / max(body_h, 1.))
    else:
        signed = -2. if road.all() else 0.
    bx0, bx1 = int(np.clip(np.floor(x1), 0, width - 1)), int(np.clip(np.ceil(x2), 1, width))
    by0, by1 = int(np.clip(np.floor(y1), 0, height - 1)), int(np.clip(np.ceil(y2), 1, height))
    bx1, by1 = max(bx0 + 1, bx1), max(by0 + 1, by1)
    crop = inverse_depth[by0:by1, bx0:bx1]
    scale = float(np.median(inverse_depth))
    if scale <= 1e-8:
        return dict.fromkeys(SCENE_COLUMNS, np.nan)
    q25, q50, q75 = np.percentile(crop, [25, 50, 75])
    return dict(zip(SCENE_COLUMNS, [float((foot == 0).mean()), float((foot == 1).mean()),
                                   float(np.clip(signed, -2, 2)), float(seen),
                                   float(q50 / scale), float((q75 - q25) / scale)]))


class SceneModels:
    def __init__(self, model_root, device="cpu"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SegformerForSemanticSegmentation
        self.torch, self.device = torch, device
        root = Path(model_root)
        seg = root / "segformer-b0-cityscapes"
        dep = root / "depth-anything-v2-small"
        self.seg_processor = AutoImageProcessor.from_pretrained(seg, local_files_only=True, use_fast=False)
        self.depth_processor = AutoImageProcessor.from_pretrained(dep, local_files_only=True, use_fast=False)
        self.seg = SegformerForSemanticSegmentation.from_pretrained(seg, local_files_only=True,
                                                                   weights_only=True).eval().to(device)
        self.depth = AutoModelForDepthEstimation.from_pretrained(dep, local_files_only=True,
                                                                use_safetensors=True).eval().to(device)
        if self.seg.config.id2label.get(0) != "road" or self.seg.config.id2label.get(1) != "sidewalk":
            raise ValueError("Unexpected segmentation class mapping")
        if self.depth.config.depth_estimation_type != "relative":
            raise ValueError("This extractor expects relative, not metric depth")

    def predict(self, images):
        torch = self.torch
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        seg_inputs = self.seg_processor(images=rgb, size={"height": 384, "width": 672}, return_tensors="pt")
        dep_inputs = self.depth_processor(images=rgb, size={"height": 294, "width": 518},
                                          keep_aspect_ratio=False, ensure_multiple_of=14, return_tensors="pt")
        seg_inputs = {k: v.to(self.device) for k, v in seg_inputs.items()}
        dep_inputs = {k: v.to(self.device) for k, v in dep_inputs.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=self.device.startswith("cuda")):
            seg = self.seg(**seg_inputs).logits
            depth = self.depth(**dep_inputs).predicted_depth
        labels = torch.nn.functional.interpolate(seg.float(), (360, 640), mode="bilinear",
                                                  align_corners=False).argmax(1).cpu().numpy().astype(np.uint8)
        depth = torch.nn.functional.interpolate(depth.float().unsqueeze(1), (360, 640), mode="bilinear",
                                                 align_corners=False)[:, 0].cpu().numpy()
        return list(zip(labels, depth))


def preview(image, labels, depth, rows, target):
    base = cv2.resize(image, (640, 360))
    colour = np.zeros_like(base)
    for value, bgr in [(0, (120, 60, 120)), (1, (220, 30, 220)), (11, (30, 30, 220))]:
        colour[labels == value] = bgr
    overlay = cv2.addWeighted(base, .65, colour, .35, 0)
    norm = np.clip((depth - np.percentile(depth, 2)) / max(float(np.percentile(depth, 98) - np.percentile(depth, 2)), 1e-8), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    for row in rows.itertuples():
        xy = np.rint(np.asarray([row.x1, row.y1, row.x2, row.y2]) * [1., 360 / 640, 1., 360 / 640]).astype(int)
        cv2.rectangle(overlay, tuple(xy[:2]), tuple(xy[2:]), (0, 255, 0), 1)
    canvas = np.zeros((450, 1280, 3), np.uint8)
    canvas[:360] = np.concatenate([overlay, heat], axis=1)
    cv2.putText(canvas, "Road / sidewalk segmentation + supplied detector boxes", (12, 384), 0, .6, (255, 255, 255), 1)
    cv2.putText(canvas, "Relative inverse depth: brighter = nearer; NOT metres", (650, 384), 0, .55, (255, 255, 255), 1)
    cv2.putText(canvas, "Independent SegFormer-B0 + Depth Anything V2 Small extraction", (12, 420), 0, .65, (255, 255, 255), 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only-videos", nargs="+")
    parser.add_argument("--cache-videos", nargs="+", default=["0085", "0237", "0313"])
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    tables = read_archive(args.input)
    all_rows = pd.concat(tables.values(), ignore_index=True)
    if args.only_videos:
        all_rows = all_rows.loc[all_rows.video_id.isin(args.only_videos)].copy()
    video_ids = sorted(all_rows.video_id.unique())
    if not len(video_ids):
        raise ValueError("No videos selected")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "per_video").mkdir(exist_ok=True)
    model_manifest = json.loads((args.models / "scene_models_manifest.json").read_text())
    configuration = {"source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                     "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "models": model_manifest, "scene_columns": SCENE_COLUMNS,
                     "segmentation_input": [384, 672], "depth_input": [294, 518], "feature_grid": [360, 640],
                     "depth_units": "dimensionless relative inverse-depth statistics, not metres",
                     "coordinate_source": "same 640x640 detector boxes as all other modalities",
                     "precision": "fp16 autocast" if args.device.startswith("cuda") else "float32",
                     "method": "independent visual features inspired by Dong 2024; no manual scene labels",
                     "torch": torch.__version__}
    config_id = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    config_path = args.output / "extraction_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        raise ValueError("Output contains different extraction settings")
    json_write(config_path, configuration)
    models = SceneModels(args.models, args.device)
    previews = {video_ids[i] for i in np.linspace(0, len(video_ids) - 1, min(12, len(video_ids))).astype(int)}
    previews.update(args.cache_videos)
    completed, started = [], time.monotonic()
    for vid in video_ids:
        selection = all_rows.loc[all_rows.video_id == vid]
        destination = args.output / "per_video" / f"{vid}.csv"
        checkpoint = destination.with_suffix(".json")
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved["config_id"] != config_id or not destination.exists():
                raise ValueError("Checkpoint mismatch")
            completed.append(saved)
            continue
        video = args.videos / f"video_{vid}.mp4"
        frames = sorted(selection.frame.unique().tolist())
        rows_by_frame = dict(tuple(selection.groupby("frame", sort=False)))
        capture = cv2.VideoCapture(str(video))
        fps, n = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        capture.release()
        if not fps or max(frames) >= n:
            raise ValueError(f"Invalid source-video frames: {vid}")
        outputs, cache_frames, cache_labels, cache_depth = [], [], [], []
        batch, indices, preview_saved = [], [], False

        def process_batch():
            nonlocal preview_saved
            maps = models.predict(batch)
            for frame, image, (labels, depth) in zip(indices, batch, maps):
                people = rows_by_frame[frame]
                for row in people.itertuples():
                    values = spatial_features(labels, depth, [row.x1, row.y1, row.x2, row.y2])
                    outputs.append({"video_id": vid, "ped_id": row.ped_id, "frame": int(frame), **values})
                if vid in previews and not preview_saved and frame >= frames[len(frames) // 2]:
                    preview(image, labels, depth, people, args.output / "previews" / f"{vid}.jpg")
                    preview_saved = True
                if vid in args.cache_videos:
                    cache_frames.append(frame)
                    cache_labels.append(labels)
                    cache_depth.append(depth.astype(np.float16))
            batch.clear(); indices.clear()

        for frame, image in read_selected_frames(video, frames):
            batch.append(image); indices.append(frame)
            if len(batch) == args.batch_size:
                process_batch()
        if batch:
            process_batch()
        result = pd.DataFrame(outputs).sort_values(KEYS)
        if len(result) != len(selection) or result.duplicated(KEYS).any():
            raise ValueError(f"Incomplete scene extraction: {vid}")
        temporary = destination.with_suffix(".csv.tmp")
        result.to_csv(temporary, index=False); temporary.replace(destination)
        if cache_frames:
            cache_dir = args.output / "demo_maps"; cache_dir.mkdir(exist_ok=True)
            np.savez_compressed(cache_dir / f"{vid}.npz", frames=np.asarray(cache_frames, np.int64),
                                segmentation=np.stack(cache_labels), inverse_depth=np.stack(cache_depth))
        item = {"config_id": config_id, "video_id": vid, "rows": len(result), "unique_frames": len(frames),
                "available_rows": int(np.isfinite(result[SCENE_COLUMNS].to_numpy()).all(axis=1).sum()),
                "fps": fps, "csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
        json_write(checkpoint, item); completed.append(item)
        progress = {"done": False, "videos": len(completed), "total_videos": len(video_ids),
                    "rows": sum(x["rows"] for x in completed), "total_rows": len(all_rows),
                    "elapsed_seconds": time.monotonic() - started}
        json_write(args.output / "progress.json", progress)
        print("SCENE_PROGRESS", json.dumps(progress), flush=True)
    full = pd.concat([pd.read_csv(args.output / "per_video" / f"{vid}.csv", dtype={"video_id": str, "ped_id": str})
                      for vid in video_ids], ignore_index=True)
    path = args.output / "scene_features.csv"; full.to_csv(path, index=False)
    if full.duplicated(KEYS).any() or len(full) != len(all_rows):
        raise ValueError("Final scene row mismatch")
    expected = all_rows[KEYS].merge(full[KEYS], on=KEYS, how="outer", indicator=True, validate="one_to_one")
    if not (expected._merge == "both").all():
        raise ValueError("Scene identities do not match pose inputs")
    coverage = {}
    if not args.only_videos:
        for split, table in tables.items():
            _, present = join_external(table, path, SCENE_COLUMNS)
            coverage[split] = {"rows": len(table), "available": int(present.sum())}
    summary = {"done": True, "rows": len(full), "videos": len(video_ids),
               "unique_frames": sum(x["unique_frames"] for x in completed), "coverage": coverage,
               "configuration": configuration, "elapsed_seconds": time.monotonic() - started,
               "source_video_fps": {x["video_id"]: x["fps"] for x in completed},
               "all_keys_preserved": True, "scene_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    json_write(args.output / "result_summary.json", summary)
    json_write(args.output / "progress.json", {"done": True, "videos": len(video_ids), "rows": len(full)})
    (args.output / "COMPLETE").write_text("All requested JAAD spatial features complete.\n")
    print("SCENE_COMPLETE", json.dumps({k: summary[k] for k in ["rows", "videos", "unique_frames", "coverage"]}), flush=True)


if __name__ == "__main__":
    main()
