"""Prepare keyed JAAD head inputs from Enzo's shared, already extracted features."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, SPLITS, PoseUnpickler, integer_column, join_external, read_archive

HEAD_COLUMNS = ["h_yaw_n", "h_pitch_n", "h_roll_n", "h_look", "h_dyaw", "h_ok"]
RAW_HEAD_COLUMNS = KEYS + ["h_pitch", "h_yaw", "h_roll", "h_look", "h_ok", "h_px"]


def head_features(table, stride=5):
    """Match Enzo's six inputs, with missing heads explicitly masked by the reader."""
    if set(table.columns) != set(RAW_HEAD_COLUMNS):
        raise ValueError("Unexpected Enzo head schema")
    table = table.copy()
    for name in KEYS[:2]:
        if table[name].isna().any():
            raise ValueError("Missing head identity")
        table[name] = table[name].astype(str)
    table["frame"] = integer_column(table.frame, "frame")
    if table.duplicated(KEYS).any() or (table.frame < 0).any():
        raise ValueError("Duplicate head keys or negative frames")
    for name in RAW_HEAD_COLUMNS[3:]:
        table[name] = pd.to_numeric(table[name], errors="raise")
    if not np.isfinite(table[RAW_HEAD_COLUMNS[3:]].to_numpy()).all():
        raise ValueError("Stage-2 head fields must be finite")
    if not table.h_ok.isin([0, 1]).all() or not table.h_look.between(0, 1).all():
        raise ValueError("Invalid head availability or looking probability")
    table = table.sort_values(KEYS).reset_index(drop=True)
    out = table[KEYS].copy()
    for angle in ["yaw", "pitch", "roll"]:
        out[f"h_{angle}_n"] = table[f"h_{angle}"] / 90.
    out["h_look"] = table.h_look
    out["h_ok"] = table.h_ok
    groups = table.groupby(KEYS[:2], sort=False)
    valid_delta = (groups.frame.diff() == stride) & (table.h_ok == 1) & (groups.h_ok.shift() == 1)
    out["h_dyaw"] = np.where(valid_delta, groups.h_yaw.diff() / 90., 0.)
    out = out[KEYS + HEAD_COLUMNS]
    # An unavailable head is not evidence that the pedestrian is facing forwards.
    # join_external turns these blanks into zero features AND present=False.
    out.loc[table.h_ok == 0, HEAD_COLUMNS] = np.nan
    return out


def prepare_heads(pose_archive, head_directory, output, stride=5):
    tables = read_archive(pose_archive)
    head_directory, output = Path(head_directory), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prepared, audit = [], {}
    for split in SPLITS:
        source = head_directory / f"head_{split}.pkl"
        with source.open("rb") as stream:
            raw = PoseUnpickler(stream).load()
        features = head_features(raw, stride)
        check = tables[split][KEYS].merge(features[KEYS], on=KEYS, how="outer",
                                           indicator=True, validate="one_to_one")
        if not (check._merge == "both").all():
            raise ValueError(f"Head identities do not match the pose archive in {split}")
        prepared.append(features)
        audit[split] = {"rows": len(raw), "available_heads": int((raw.h_ok == 1).sum()),
                        "all_pose_keys_match": True, "head_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    csv = output / "head_features.csv"
    pd.concat(prepared, ignore_index=True).to_csv(csv, index=False)
    for split in SPLITS:
        values, present = join_external(tables[split], csv, HEAD_COLUMNS)
        if int(present.sum()) != audit[split]["available_heads"]:
            raise ValueError("Head missingness changed during CSV export")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite model input")
    report = {"source": "Enzo shared JAAD stage-2 features", "head_columns": HEAD_COLUMNS,
              "output": str(csv.resolve()), "stride": stride, "splits": audit,
              "missing_heads": "All six fields blank; reader masks this modality, retaining the row.",
              "evaluation": "Preserve existing train/val/test; do not mix into CV because stage 2 saw train look labels."}
    (output / "head_preparation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_heads(args.input, args.heads, args.output), indent=2))


if __name__ == "__main__":
    main()
