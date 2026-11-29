"""PIE annotation adapter. No downloaded repository code is imported or executed."""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .download_jaad import download, extract_checked

OFFICIAL_SOURCE = "https://codeload.github.com/aras62/PIE/zip/refs/heads/master"
VIDEO_BASE = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips"
# Verified against the official utilities/pie_data.py::_get_image_set_ids.
DEFAULT_SPLIT = {"set01": "train", "set02": "train", "set03": "test",
                 "set04": "train", "set05": "val", "set06": "val"}
ANCHORS = ["crossing_point", "critical_point", "exp_start_point"]
BASE_COLUMNS = ["video_id", "ped_id", "frame", "x1", "y1", "x2", "y2", "kx", "ky", "kc", "dp", "label"]


def json_write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def prepare_annotations(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "annotations").exists() or not (root / "annotations_attributes").exists():
        source = root / "official_source.zip"
        download(OFFICIAL_SOURCE, source)
        extract_checked(source, root / "official_source")
        for name in ["annotations", "annotations_attributes"]:
            extract_checked(root / "official_source/PIE-master/annotations" / f"{name}.zip", root)
    return root


def parse_video(annotation, attribute, stride=5):
    annotation, attribute = Path(annotation), Path(attribute)
    sid = annotation.parent.name
    video = annotation.name.removesuffix("_annt.xml")
    if not re.fullmatch(r"set0[1-6]", sid) or not re.fullmatch(r"video_\d{4}", video):
        raise ValueError("Unexpected official video identifier")
    canonical = f"{sid}/{video}"
    pedestrians = {}
    for element in ET.parse(attribute).getroot().findall("pedestrian"):
        pid = element.get("id")
        if pid in pedestrians:
            raise ValueError(f"Repeated pedestrian attributes: {pid}")
        pedestrians[pid] = {"dataset": "PIE", "set_id": sid, "video_name": video,
                            "video_id": canonical, "ped_id": pid, "split": DEFAULT_SPLIT[sid],
                            "label": int(element.get("crossing")),
                            **{a: int(element.get(a)) for a in ANCHORS},
                            "intention_prob": float(element.get("intention_prob"))}
    doc = ET.parse(annotation).getroot()
    width = int(doc.findtext(".//original_size/width"))
    height = int(doc.findtext(".//original_size/height"))
    rows = []
    excluded = 0
    for track in doc.findall("track"):
        if track.get("label") != "pedestrian":
            continue
        for box in track.findall("box"):
            if box.get("outside") != "0":
                continue
            frame = int(box.get("frame"))
            if frame % stride:
                continue
            attributes = {a.get("name"): a.text for a in box.findall("attribute")}
            pid = attributes.get("id")
            if pid not in pedestrians:
                excluded += 1
                continue
            coordinates = [float(box.get(n)) for n in ["xtl", "ytl", "xbr", "ybr"]]
            if not np.isfinite(coordinates).all() or coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
                raise ValueError(f"Invalid annotation box in {canonical} frame {frame}")
            rows.append({**pedestrians[pid], "frame": frame,
                         **dict(zip(["x1_native", "y1_native", "x2_native", "y2_native"], coordinates)),
                         "width": width, "height": height, "occlusion": attributes.get("occlusion", "unknown")})
    table = pd.DataFrame(rows)
    if len(table) and table.duplicated(["video_id", "ped_id", "frame"]).any():
        raise ValueError(f"Duplicate annotation keys in {canonical}")
    info = {"video_id": canonical, "set_id": sid, "video_name": video,
            "split": DEFAULT_SPLIT[sid], "url": f"{VIDEO_BASE}/{canonical}.mp4",
            "width": width, "height": height, "annotated_video_frames": int(doc.findtext(".//task/size")),
            "sampled_person_rows": len(table), "pedestrians": len(pedestrians),
            "unattributed_boxes_excluded": excluded}
    return table.sort_values(["frame", "ped_id"]).reset_index(drop=True), list(pedestrians.values()), info


def prepare_manifest(root, output, stride=5):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables, pedestrians, videos = [], [], []
    for annotation in sorted((root / "annotations").glob("set*/video_*_annt.xml")):
        attribute = root / "annotations_attributes" / annotation.parent.name / annotation.name.replace("_annt.xml", "_attributes.xml")
        table, people, info = parse_video(annotation, attribute, stride)
        tables.append(table)
        pedestrians.extend(people)
        videos.append(info)
    if len(videos) != 53:
        raise ValueError(f"Expected 53 PIE videos; got {len(videos)}")
    rows = pd.concat(tables, ignore_index=True)
    people = pd.DataFrame(pedestrians)
    if people.ped_id.duplicated().any():
        raise ValueError("PIE pedestrian IDs must remain unique")
    rows.to_csv(output / "frame_manifest.csv.gz", index=False)
    people.to_csv(output / "pedestrian_metadata.csv", index=False)
    labels = {str(int(k)): int(v) for k, v in people.label.value_counts().items()}
    summary = {"dataset": "PIE", "source": "https://github.com/aras62/PIE",
               "videos": videos, "stride_original_frames": stride, "total_videos": len(videos),
               "total_pedestrians": len(people), "total_sampled_person_rows": len(rows),
               "labels_by_pedestrian": labels, "default_split": DEFAULT_SPLIT,
               "canonical_video_id": "setXX/video_XXXX; set is never discarded",
               "box_source": "official PIE ground-truth boxes, not the private JAAD-finetuned detector",
               "anchors": "All original crossing_point, critical_point and exp_start_point are preserved; no silent equivalence to JAAD decision_point.",
               "binary_task": "Original crossing labels retained: 1=crossing, 0=not crossing, -1=irrelevant; no relabeling."}
    # Stable identity for checkpoint/resume, independent of filesystem locations.
    summary["manifest_sha256"] = hashlib.sha256((output / "frame_manifest.csv.gz").read_bytes()).hexdigest()
    json_write(output / "manifest.json", summary)
    return rows, summary


def export_compatible(per_video_directory, manifest_directory, output):
    """Write both explicit event-anchor choices without rerunning pose inference."""
    per_video_directory, manifest_directory, output = map(Path, [per_video_directory, manifest_directory, output])
    manifest = json.loads((manifest_directory / "manifest.json").read_text(encoding="utf-8"))
    tables = []
    for video in manifest["videos"]:
        path = per_video_directory / (video["video_id"].replace("/", "__") + ".pkl")
        table = pd.read_pickle(path)  # Only our own newly written pose outputs, never downloaded pickle data.
        if len(table) != video["sampled_person_rows"]:
            raise ValueError(f"Incomplete pose rows for {video['video_id']}")
        tables.append(table)
    all_rows = pd.concat(tables, ignore_index=True).sort_values(["video_id", "ped_id", "frame"])
    if all_rows.duplicated(["video_id", "ped_id", "frame"]).any():
        raise ValueError("Repeated output keys")
    for anchor in ["crossing_point", "critical_point"]:
        folder = output / f"pose_{anchor}"
        folder.mkdir(parents=True, exist_ok=True)
        for split in ["train", "val", "test"]:
            selected = all_rows.loc[all_rows.split == split].copy()
            selected["dp"] = selected[anchor].astype(np.int64)
            compatible = selected[BASE_COLUMNS].reset_index(drop=True)
            # Object-backed strings keep compatibility with older pandas and the
            # restricted reader used for the original JAAD archive.
            for column in ["video_id", "ped_id"]:
                compatible[column] = compatible[column].astype(object)
            for column in ["frame", "dp", "label"]:
                compatible[column] = compatible[column].astype(np.int64)
            for column in ["x1", "y1", "x2", "y2"]:
                compatible[column] = compatible[column].astype(np.float32)
            # pandas 3 also infers StringArray for column labels unless explicit.
            compatible.columns = pd.Index(BASE_COLUMNS, dtype=object)
            compatible.to_pickle(folder / f"pose_{split}.pkl")
        with zipfile.ZipFile(output / f"PIE_pose_pickles_{anchor}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for split in ["train", "val", "test"]:
                archive.write(folder / f"pose_{split}.pkl", f"pose_{split}.pkl")
    metadata_columns = [c for c in all_rows.columns if c not in ["kx", "ky", "kc"]]
    all_rows[metadata_columns].to_csv(output / "frame_metadata.csv.gz", index=False)
    return all_rows
