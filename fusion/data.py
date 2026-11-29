"""Read the supplied pose archive and align features without executing arbitrary pickle globals."""
from __future__ import annotations

import importlib
import io
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["video_id", "ped_id", "frame"]
SPLITS = ["train", "val", "test"]
REQUIRED = KEYS + ["x1", "y1", "x2", "y2", "kx", "ky", "kc", "dp", "label"]
ALLOWED_GLOBALS = {
    # pandas 3.1 serializes public class names; older releases use core modules.
    ("pandas", "DataFrame"), ("pandas", "Index"), ("pandas", "RangeIndex"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy", "dtype"), ("numpy", "ndarray"), ("builtins", "slice"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
}


class PoseUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")
        return getattr(importlib.import_module(module), name)


def integer_column(values, name):
    numeric = pd.to_numeric(values, errors="raise")
    if numeric.isna().any() or not np.isfinite(numeric).all() or (numeric % 1 != 0).any():
        raise ValueError(f"{name} must contain finite integers")
    return numeric.astype(np.int64)


def read_archive(path):
    tables = {}
    with zipfile.ZipFile(path) as archive:
        for split in SPLITS:
            members = [n for n in archive.namelist() if Path(n).name == f"pose_{split}.pkl"]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one pose_{split}.pkl")
            if archive.getinfo(members[0]).file_size > 100_000_000:
                raise ValueError("Unexpectedly large pickle")
            table = PoseUnpickler(io.BytesIO(archive.read(members[0]))).load()
            if not isinstance(table, pd.DataFrame) or set(table.columns) != set(REQUIRED):
                raise ValueError(f"Unexpected schema in {split}")
            table = table.copy()
            for col in ["video_id", "ped_id"]:
                if table[col].isna().any():
                    raise ValueError(f"Missing {col}")
                table[col] = table[col].astype(str)
            for col in ["frame", "dp", "label"]:
                table[col] = integer_column(table[col], col)
            if table.duplicated(KEYS).any() or (table.frame < 0).any():
                raise ValueError(f"Duplicate keys or negative frame in {split}")
            if not table.label.isin([-1, 0, 1]).all():
                raise ValueError("Unknown label encoding; expected -1, 0, 1")
            boxes = table[["x1", "y1", "x2", "y2"]].to_numpy(float)
            if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
                raise ValueError("Invalid bounding boxes")
            for col in ["kx", "ky", "kc"]:
                points = np.asarray(table[col].tolist(), dtype=np.float32)
                if points.shape != (len(table), 17) or not np.isfinite(points).all():
                    raise ValueError(f"Invalid keypoints in {col}")
                if col == "kc" and ((points < 0) | (points > 1)).any():
                    raise ValueError("Keypoint confidence must be in [0, 1]")
            track = table.groupby(["video_id", "ped_id"])
            if track.label.nunique().max() != 1 or track.dp.nunique().max() != 1:
                raise ValueError("A track has inconsistent labels or decision points")
            tables[split] = table.sort_values(KEYS).reset_index(drop=True)
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if set(tables[left].video_id) & set(tables[right].video_id):
                raise ValueError(f"Video leakage between {left} and {right}")
    return tables


def join_external(table, path, columns):
    """A left join: unavailable modalities never remove an original example."""
    other = pd.read_csv(path, dtype={"video_id": str, "ped_id": str})
    if not columns or len(columns) != len(set(columns)) or set(columns) & set(REQUIRED):
        raise ValueError("Specify distinct feature names, excluding IDs, labels and dp")
    expected = set(KEYS + columns)
    if set(other.columns) != expected:
        raise ValueError(f"{path}: expected exactly {sorted(expected)}; got {list(other.columns)}")
    if other[KEYS].isna().any().any():
        raise ValueError("External feature keys cannot be missing")
    other["frame"] = integer_column(other.frame, "frame")
    if other.duplicated(KEYS).any():
        raise ValueError("Duplicate external keys would multiply examples")
    for col in columns:
        other[col] = pd.to_numeric(other[col], errors="raise")
    merged = table[KEYS].merge(other, on=KEYS, how="left", sort=False, validate="one_to_one")
    values = merged[columns].to_numpy(np.float32, copy=True)
    present = np.isfinite(values).all(axis=1)
    values[~present] = 0
    return values, present


@dataclass
class FrameData:
    table: pd.DataFrame
    features: dict[str, np.ndarray]
    present: dict[str, np.ndarray]
    names: dict[str, list[str]]


def build_features(table, stride=5, confidence=0.3):
    boxes = table[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
    origin = boxes[:, :2]
    size = boxes[:, 2:] - origin
    center = origin + size / 2
    area = size.prod(axis=1)
    kx, ky, kc = [np.asarray(table[c].tolist(), np.float32) for c in ["kx", "ky", "kc"]]
    reliable = kc >= confidence
    points = (np.stack([kx, ky], axis=2) - origin[:, None, :]) / size[:, None, :]
    points[~reliable] = 0
    box = np.column_stack([center, np.zeros_like(center), np.ones(len(table)), size[:, 0] / size[:, 1]])
    velocity = np.zeros_like(points)
    for _, g in table.groupby(["video_id", "ped_id"], sort=False):
        idx = g.index.to_numpy()
        previous, current = idx[:-1], idx[1:]
        adjacent = table.frame.to_numpy()[current] - table.frame.to_numpy()[previous] == stride
        previous, current = previous[adjacent], current[adjacent]
        box[current, 2:4] = center[current] - center[previous]
        box[current, 4] = area[current] / area[previous]
        valid = reliable[current] & reliable[previous]
        delta = points[current] - points[previous]
        delta[~valid] = 0
        velocity[current] = delta
    body = np.concatenate([points, kc[:, :, None], velocity], axis=2).reshape(len(table), 85)
    return FrameData(
        table=table,
        features={"box": box.astype(np.float32), "body": body.astype(np.float32)},
        present={"box": np.ones(len(table), bool), "body": reliable.any(axis=1)},
        names={"box": ["cx", "cy", "delta_cx", "delta_cy", "area_ratio", "aspect_ratio"],
               "body": [f"joint{j}_{f}" for j in range(17) for f in ["x", "y", "confidence", "dx", "dy"]]},
    )


@dataclass
class Windows:
    indices: np.ndarray
    metadata: pd.DataFrame


def make_windows(table, length=10, stride=5, fps=30, horizon=None, fps_by_video=None):
    """Rolling windows end strictly before dp; fixed-horizon windows occur once per track.

    Fixed horizons select the last sampled frame no later than dp - horizon*fps.
    A stride-1 frame tolerance avoids silently evaluating much earlier predictions.
    Every window must contain all exact sampled frames; missing frames are not bridged.
    """
    windows, records = [], []
    for (video, ped), g in table.groupby(["video_id", "ped_id"], sort=False):
        track_fps = float(fps_by_video[video]) if fps_by_video is not None else fps
        if not np.isfinite(track_fps) or track_fps <= 0:
            raise ValueError(f"Invalid source video FPS: {video}")
        label, dp = int(g.label.iloc[0]), int(g.dp.iloc[0])
        if label not in [0, 1] or dp < 0:
            continue
        lookup = dict(zip(g.frame.astype(int), g.index.astype(int)))
        cutoff = dp - 1 if horizon is None else dp - max(1, int(round(horizon * track_fps)))
        ends = [f for f in lookup if f <= cutoff]
        if horizon is not None:
            ends = [max(ends)] if ends and cutoff - max(ends) < stride else []
        for end in ends:
            wanted = list(range(end - (length - 1) * stride, end + 1, stride))
            if not all(f in lookup for f in wanted):
                continue
            windows.append([lookup[f] for f in wanted])
            records.append({"video_id": video, "ped_id": ped, "start_frame": wanted[0],
                            "end_frame": end, "dp": dp, "label": label,
                            "seconds_before_dp": (dp - end) / track_fps})
    columns = ["video_id", "ped_id", "start_frame", "end_frame", "dp", "label", "seconds_before_dp"]
    return Windows(np.asarray(windows, np.int64).reshape(-1, length), pd.DataFrame(records, columns=columns))


def fit_scalers(data, windows):
    """Only unique frames actually used in training windows contribute to statistics."""
    rows = np.unique(windows.indices)
    if not len(rows):
        raise ValueError("No eligible training windows")
    scalers = {}
    for group, values in data.features.items():
        valid = rows[data.present[group][rows]]
        if not len(valid):
            raise ValueError(f"No usable training features for {group}")
        mean = values[valid].mean(axis=0, dtype=np.float64).astype(np.float32)
        std = values[valid].std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1
        scalers[group] = {"mean": mean, "std": std}
    return scalers


def normalize(data, scalers):
    result = {}
    for group, values in data.features.items():
        normalized = (values - scalers[group]["mean"]) / scalers[group]["std"]
        normalized[~data.present[group]] = 0
        if not np.isfinite(normalized).all():
            raise ValueError(f"Non-finite normalized features in {group}")
        result[group] = normalized.astype(np.float32)
    return result


def window_counts(windows):
    return metadata_counts(windows.metadata)


def metadata_counts(t):
    return {"windows": len(t), "tracks": len(t[["video_id", "ped_id"]].drop_duplicates()),
            "stay_windows": int((t.label == 0).sum()), "cross_windows": int((t.label == 1).sum()),
            "stay_tracks": len(t.loc[t.label == 0, ["video_id", "ped_id"]].drop_duplicates()),
            "cross_tracks": len(t.loc[t.label == 1, ["video_id", "ped_id"]].drop_duplicates())}
