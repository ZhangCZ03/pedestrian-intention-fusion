"""Verify completed PIE pose archives against every requested official annotation row."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .data import read_archive
from .pie_dataset import json_write


def verify(manifest_directory, output, cache=None):
    manifest_directory, output = Path(manifest_directory), Path(output)
    if not (output / "COMPLETE").exists():
        raise ValueError("Full-dataset extraction has not completed")
    manifest = json.loads((manifest_directory / "manifest.json").read_text(encoding="utf-8"))
    expected = pd.read_csv(manifest_directory / "frame_manifest.csv.gz",
                            dtype={c: str for c in ["video_id", "ped_id", "set_id", "video_name", "split"]})
    keys = ["video_id", "ped_id", "frame"]
    expected = expected.sort_values(keys).reset_index(drop=True)
    verified = {}
    previous = None
    for anchor in ["crossing_point", "critical_point"]:
        archive = output / f"PIE_pose_pickles_{anchor}.zip"
        tables = read_archive(archive)
        frames = []
        for split, table in tables.items():
            table = table.copy()
            table["split"] = split
            frames.append(table)
        actual = pd.concat(frames, ignore_index=True).sort_values(keys).reset_index(drop=True)
        if len(actual) != manifest["total_sampled_person_rows"]:
            raise ValueError("Incomplete archive row count")
        if actual[keys].to_numpy().tolist() != expected[keys].to_numpy().tolist():
            raise ValueError("Archive identities differ from official manifest")
        np.testing.assert_array_equal(actual.label, expected.label)
        np.testing.assert_array_equal(actual.split, expected.split)
        np.testing.assert_array_equal(actual.dp, expected[anchor])
        native = expected[["x1_native", "y1_native", "x2_native", "y2_native"]].to_numpy()
        scales = np.column_stack([640 / expected.width, 640 / expected.height,
                                  640 / expected.width, 640 / expected.height])
        np.testing.assert_allclose(actual[["x1", "y1", "x2", "y2"]].to_numpy(), native * scales,
                                   rtol=1e-5, atol=1e-4)
        for column in ["kx", "ky", "kc"]:
            values = np.asarray(actual[column].tolist(), np.float32)
            if values.shape != (len(actual), 17) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {column}")
            limit = 1. if column == "kc" else 640.
            if ((values < 0) | (values > limit)).any():
                raise ValueError(f"Out-of-range {column}")
        if previous is not None:
            for column in ["kx", "ky", "kc"]:
                np.testing.assert_array_equal(np.asarray(actual[column].tolist()), np.asarray(previous[column].tolist()))
        previous = actual
        with archive.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        verified[anchor] = {"rows": len(actual), "pedestrians": int(actual.ped_id.nunique()),
                            "split_rows": {s: len(t) for s, t in tables.items()},
                            "sha256": digest, "bytes": archive.stat().st_size}
    metadata = pd.read_csv(output / "frame_metadata.csv.gz", dtype={"video_id": str, "ped_id": str})
    metadata = metadata.sort_values(keys).reset_index(drop=True)
    if metadata[keys].to_numpy().tolist() != expected[keys].to_numpy().tolist():
        raise ValueError("Full metadata does not align with feature archives")
    video_index = {}
    if cache is not None:
        for video in manifest["videos"]:
            path = Path(cache) / video["set_id"] / f"{video['video_name']}.mp4"
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise ValueError(f"Unreadable source video: {path}")
            item = {"fps": float(capture.get(cv2.CAP_PROP_FPS)),
                    "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                    "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), "bytes": path.stat().st_size}
            capture.release()
            selection = expected.loc[expected.video_id == video["video_id"]]
            if selection.frame.max() >= item["frame_count"]:
                raise ValueError("Pose row points beyond the actual source video")
            if (item["width"], item["height"]) != (video["width"], video["height"]):
                raise ValueError("Source-video/annotation dimensions differ")
            video_index[video["video_id"]] = item
        json_write(output / "video_index.json", video_index)
    confidence = np.asarray(previous.kc.tolist(), np.float32)
    heights = expected.y2_native.to_numpy() - expected.y1_native.to_numpy()
    coverage = {}
    for name, mask in [("under_60px", heights < 60), ("60_to_120px", (heights >= 60) & (heights < 120)),
                       ("120px_or_larger", heights >= 120)]:
        coverage[name] = {"rows": int(mask.sum()), "rows_with_reliable_joint": int((confidence[mask].max(axis=1) >= .3).sum())}
    result = {"verified": True, "official_videos": manifest["total_videos"],
              "requested_rows": manifest["total_sampled_person_rows"], "all_requested_keys_preserved": True,
              "original_labels_and_anchors_preserved": True, "all_keypoints_finite_and_in_bounds": True,
              "same_pose_predictions_in_both_anchor_exports": True, "archives": verified,
              "source_video_headers_checked": len(video_index), "coverage_by_native_body_height": coverage,
              "note": "Coverage is detector availability, not ground-truth keypoint accuracy."}
    json_write(output / "verification.json", result)
    return result


def preview_grid(output):
    output = Path(output)
    paths = sorted((output / "previews").glob("*.jpg"))
    chosen = [paths[i] for i in np.linspace(0, len(paths) - 1, min(12, len(paths))).astype(int)]
    columns, width, height = 4, 300, 440
    canvas = Image.new("RGB", (columns * width, height * ((len(chosen) + columns - 1) // columns)), "#171c24")
    draw = ImageDraw.Draw(canvas)
    for i, path in enumerate(chosen):
        picture = Image.open(path).convert("RGB")
        picture.thumbnail((width - 12, height - 42))
        x, y = (i % columns) * width, (i // columns) * height
        canvas.paste(picture, (x + (width - picture.width) // 2, y + 32))
        draw.text((x + 8, y + 9), path.stem.replace("__", "/"), fill="white")
    canvas.save(output / "PIE_pose_examples.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    result = verify(args.manifest_dir, args.output, args.cache)
    preview_grid(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
