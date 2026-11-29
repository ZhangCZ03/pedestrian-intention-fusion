"""Batch PIE body-pose extraction from official boxes with the midterm YOLO26x-pose model.

Uses original frame numbers, bounded crop batches and one atomic checkpoint per video.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from .pie_dataset import export_compatible, json_write

POSE_FIELDS = ["x1", "y1", "x2", "y2", "kx", "ky", "kc", "pose_status", "pose_iou"]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
            (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def iou(boxes, target):
    boxes, target = np.asarray(boxes, np.float32), np.asarray(target, np.float32)
    intersection = np.maximum(np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]), 0).prod(axis=1)
    union = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1) + np.maximum(target[2:] - target[:2], 0).prod() - intersection
    return intersection / np.maximum(union, 1e-8)


def make_crop(image, box, crop_height=384, padding=0.25):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
    if right <= left or bottom <= top:
        raise ValueError("Annotation crop is outside the image")
    crop = image[top:bottom, left:right]
    resized_width = max(8, int(crop_height * crop.shape[1] / crop.shape[0]))
    resized = cv2.resize(crop, (resized_width, crop_height))
    sx, sy = resized_width / crop.shape[1], crop_height / crop.shape[0]
    target = [(x1 - left) * sx, (y1 - top) * sy, (x2 - left) * sx, (y2 - top) * sy]
    return resized, {"left": left, "top": top, "sx": sx, "sy": sy,
                     "width": width, "height": height, "target": target}


def restore_keypoints(keypoints, meta):
    keypoints = np.asarray(keypoints, np.float32)
    if keypoints.shape != (17, 3):
        raise ValueError(f"Expected 17 COCO keypoints, got {keypoints.shape}")
    if not np.isfinite(keypoints).all():
        raise ValueError("Non-finite pose output")
    xy, confidence = keypoints[:, :2], np.clip(keypoints[:, 2], 0, 1)
    valid = (confidence > 0) & (xy != 0).any(axis=1)
    x = ((xy[:, 0] / meta["sx"] + meta["left"]) * 640 / meta["width"]).clip(0, 640)
    y = ((xy[:, 1] / meta["sy"] + meta["top"]) * 640 / meta["height"]).clip(0, 640)
    x[~valid], y[~valid], confidence[~valid] = 0, 0, 0
    return x, y, confidence


def read_selected_frames(path, frame_numbers):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode {path}")
    position = 0
    try:
        for wanted in sorted(set(int(f) for f in frame_numbers)):
            if wanted < position:
                raise ValueError("Frame requests must move forward")
            if wanted - position > 90:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, wanted):
                    raise RuntimeError(f"Cannot seek to original frame {wanted}")
                position = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            while position < wanted:
                if not cap.grab():
                    raise RuntimeError(f"Cannot reach original frame {wanted}")
                position += 1
            success, frame = cap.read()
            if not success:
                raise RuntimeError(f"Cannot read original frame {wanted}")
            position += 1
            reported = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            if reported != wanted + 1:
                raise RuntimeError(f"Unexpected frame index: wanted {wanted}, decoded position {reported}")
            yield wanted, frame
    finally:
        cap.release()


def preprocess_midterm(frame):
    """Match the team's 640-square CLAHE preprocessing before restoring aspect ratio."""
    height, width = frame.shape[:2]
    square = cv2.resize(frame, (640, 640))
    lab = cv2.cvtColor(square, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3., tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.resize(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), (width, height))


def zero_pose(row, status):
    return {**row, "kx": [0.] * 17, "ky": [0.] * 17, "kc": [0.] * 17,
            "pose_status": status, "pose_iou": 0.}


def save_preview(result, keypoints, meta, path, caption):
    image = result.orig_img.copy()
    xy, confidence = keypoints[:, :2], keypoints[:, 2]
    for left, right in SKELETON:
        if confidence[left] >= .3 and confidence[right] >= .3:
            cv2.line(image, tuple(xy[left].astype(int)), tuple(xy[right].astype(int)), (30, 240, 60), 2)
    for point, score in zip(xy, confidence):
        if score >= .3:
            cv2.circle(image, tuple(point.astype(int)), 3, (0, 180, 255), -1)
    x1, y1, x2, y2 = map(int, meta["target"])
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 160, 20), 1)
    canvas = cv2.copyMakeBorder(image, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(canvas, caption, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not save {path}")


def process_video(model, path, table, args, preview, progress_callback):
    output, crops, pending = [], [], []
    best_preview = -1
    groups = {int(frame): g for frame, g in table.groupby("frame", sort=True)}
    started = time.monotonic()

    def flush():
        nonlocal best_preview
        if not crops:
            return
        results = model.predict(crops, imgsz=args.imgsz, batch=args.batch_size, conf=.1,
                                device=args.device, quantize=16 if args.device != "cpu" else 32, verbose=False)
        if len(results) != len(pending):
            raise RuntimeError("Pose batch size mismatch")
        for result, (row, meta) in zip(results, pending):
            if result.boxes is None or result.keypoints is None or not len(result.boxes):
                output.append(zero_pose(row, "no_pose_detection"))
                continue
            overlap = iou(result.boxes.xyxy.detach().float().cpu().numpy(), meta["target"])
            index = int(np.argmax(overlap))
            if overlap[index] < args.min_pose_iou:
                output.append(zero_pose(row, "pose_did_not_match_target"))
                continue
            keypoints = result.keypoints.data[index].detach().float().cpu().numpy()
            x, y, confidence = restore_keypoints(keypoints, meta)
            output.append({**row, "kx": x.tolist(), "ky": y.tolist(), "kc": confidence.tolist(),
                           "pose_status": "predicted", "pose_iou": float(overlap[index])})
            score = int((confidence >= .3).sum())
            if score > best_preview:
                best_preview = score
                save_preview(result, keypoints, meta, preview,
                             f"{row['ped_id']} frame={row['frame']} joints={score}/17")
        crops.clear()
        pending.clear()
        progress_callback(len(output), len(table), time.monotonic() - started)

    for frame_number, original in read_selected_frames(path, groups):
        image = preprocess_midterm(original) if args.preprocess == "midterm" else original
        height, width = image.shape[:2]
        for record in groups[frame_number].to_dict("records"):
            if (width, height) != (int(record["width"]), int(record["height"])):
                raise ValueError(f"Video/annotation resolution mismatch for {record['video_id']}")
            box = [record[f"{c}_native"] for c in ["x1", "y1", "x2", "y2"]]
            record.update({"x1": box[0] * 640 / width, "y1": box[1] * 640 / height,
                           "x2": box[2] * 640 / width, "y2": box[3] * 640 / height})
            crop, meta = make_crop(image, box, args.imgsz)
            crops.append(crop)
            pending.append((record, meta))
            if len(crops) >= args.batch_size:
                flush()
    flush()
    result = pd.DataFrame(output).sort_values(["video_id", "ped_id", "frame"]).reset_index(drop=True)
    expected_keys = table[["video_id", "ped_id", "frame"]].sort_values(["video_id", "ped_id", "frame"]).reset_index(drop=True)
    if not result[["video_id", "ped_id", "frame"]].equals(expected_keys):
        raise ValueError("Output examples differ from the complete annotation manifest")
    return result


def summarize(table):
    confidence = np.asarray(table.kc.tolist(), np.float32)
    return {"rows": len(table), "pedestrians": int(table.ped_id.nunique()),
            "pose_found_rows": int((confidence.max(axis=1) > 0).sum()),
            "reliable_joint_rows": int((confidence.max(axis=1) >= .3).sum()),
            "at_least_8_reliable_joints_rows": int(((confidence >= .3).sum(axis=1) >= 8).sum()),
            "mean_keypoint_confidence": float(confidence.mean()),
            "missing_pose_rows": int((confidence.max(axis=1) == 0).sum())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("weights/yolo26x-pose.pt"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--min-pose-iou", type=float, default=.1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--preprocess", choices=["native", "midterm"], default="native")
    args = parser.parse_args(argv)
    args.manifest, args.cache, args.output, args.model = [p.resolve() for p in [args.manifest, args.cache, args.output, args.model]]
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ["per_video", "previews"]:
        (args.output / name).mkdir(exist_ok=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output / "ultralytics_config"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    import ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU requested but unavailable")
    model = YOLO(str(args.model))
    model_sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    frames = pd.read_csv(args.manifest.parent / "frame_manifest.csv.gz",
                         dtype={c: str for c in ["dataset", "set_id", "video_id", "video_name", "ped_id", "split"]})
    configuration = {"model": args.model.name, "model_sha256": model_sha,
                     "manifest_sha256": manifest["manifest_sha256"], "stride": manifest["stride_original_frames"],
                     "imgsz": args.imgsz, "min_pose_iou": args.min_pose_iou,
                     "box_source": manifest["box_source"], "coordinate_system": "stretched 640x640",
                     "preprocess": args.preprocess,
                     "crop": "native-image 25% padded person crop; resize crop height to 384; output in 640 coordinates",
                     "half_precision": args.device != "cpu", "torch": torch.__version__,
                     "ultralytics": ultralytics.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                     "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device != "cpu" else None}
    configuration_id = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    config_path = args.output / "extraction_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != configuration:
        raise ValueError("Output directory contains a different extraction configuration")
    json_write(config_path, configuration)
    completed, pending = {}, list(manifest["videos"])
    started, last_report = time.monotonic(), 0.

    def progress(current_rows=0, total_rows=0, seconds=0., current_video=None):
        nonlocal last_report
        now = time.monotonic()
        state = {"completed_videos": len(completed), "total_videos": len(manifest["videos"]),
                 "completed_rows": sum(s["rows"] for s in completed.values()),
                 "total_rows": manifest["total_sampled_person_rows"], "current_video": current_video,
                 "current_video_rows": current_rows, "current_video_total_rows": total_rows,
                 "elapsed_seconds": now - started, "done": False}
        json_write(args.output / "progress.json", state)
        if now - last_report >= 30:
            print("POSE_PROGRESS", json.dumps(state), flush=True)
            last_report = now

    while pending:
        ready = None
        for video in pending:
            stem = video["video_id"].replace("/", "__")
            checkpoint = args.output / "per_video" / f"{stem}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                if saved["configuration_id"] != configuration_id:
                    raise ValueError("Checkpoint configuration mismatch")
                completed[video["video_id"]] = saved["summary"]
                ready = (video, None)
                break
            path = args.cache / video["set_id"] / f"{video['video_name']}.mp4"
            if path.exists():
                ready = (video, path)
                break
        if ready is None:
            download_status = args.cache / "download_status.json"
            if download_status.exists():
                status = json.loads(download_status.read_text(encoding="utf-8"))
                failed = [v for v in pending if v["video_id"] in status.get("failed", {})]
                if failed:
                    from .pie_fetch import fetch_video
                    fetch_video(failed[0], args.cache)
                    continue
            progress()
            time.sleep(5)
            continue
        video, path = ready
        if path is not None:
            vid = video["video_id"]
            stem = vid.replace("/", "__")
            selection = frames.loc[frames.video_id == vid].copy()
            progress(current_video=vid, total_rows=len(selection))
            print(f"PROCESSING {vid}: {len(selection)} person frames", flush=True)
            result = process_video(model, path, selection, args, args.output / "previews" / f"{stem}.jpg",
                                   lambda n, total, elapsed: progress(n, total, elapsed, vid))
            filename = args.output / "per_video" / f"{stem}.pkl"
            temporary = filename.with_suffix(".pkl.tmp")
            result.to_pickle(temporary)
            temporary.replace(filename)
            summary = summarize(result)
            completed[vid] = summary
            json_write(args.output / "per_video" / f"{stem}.json",
                       {"configuration_id": configuration_id, "video_id": vid, "summary": summary,
                        "source_url": video["url"], "video_bytes": path.stat().st_size})
            print(f"VIDEO_COMPLETED {len(completed)}/53 {vid}: {summary}", flush=True)
        pending.remove(video)
        progress()
    all_rows = export_compatible(args.output / "per_video", args.manifest.parent, args.output)
    summary = {"done": True, "dataset": "PIE", "total_videos": len(completed),
               "total_pedestrians_in_annotations": manifest["total_pedestrians"],
               "configuration": configuration, "all": summarize(all_rows),
               "splits": {s: summarize(g) for s, g in all_rows.groupby("split")},
               "labels_by_pedestrian": manifest["labels_by_pedestrian"],
               "elapsed_seconds": time.monotonic() - started,
               "important": ["Pose coverage is not keypoint accuracy; PIE has no matching keypoint ground truth for mAP here.",
                             "Boxes come from PIE annotations; JAAD midterm boxes came from a fine-tuned detector.",
                             "Two legacy archives differ only in the explicit dp anchor; do not concatenate them as independent samples.",
                             "All original event anchors are retained in frame_metadata.csv.gz; coordinate team evaluation before fusion."]}
    if summary["all"]["rows"] != manifest["total_sampled_person_rows"]:
        raise ValueError("Final extraction is incomplete")
    json_write(args.output / "result_summary.json", summary)
    json_write(args.output / "progress.json", {"done": True, "completed_videos": len(completed),
               "completed_rows": len(all_rows), "total_rows": len(all_rows)})
    (args.output / "COMPLETE").write_text("All 53 official PIE videos completed and exported.\n", encoding="utf-8")
    print("EXTRACTION_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
